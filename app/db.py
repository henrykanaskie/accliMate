import time
from threading import RLock

import chromadb
from chromadb.config import Settings
from fastapi import HTTPException

# Persistent client — data survives restarts
_client = chromadb.PersistentClient(
    path="./chroma_data",
    settings=Settings(chroma_product_telemetry_impl="no_telemetry.NoTelemetry"),
)


def get_client() -> chromadb.Client:
    return _client


_server_lock = None


def lock_data_dir() -> None:
    """Exit if another server already uses this data. Two of them would swap and
    delete each other's indexes."""
    global _server_lock
    if _server_lock is not None:
        return
    try:
        import fcntl
    except ImportError:  # Windows
        return
    lock = open("./chroma_data/.server.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock.close()
        raise SystemExit("Another AccliMate server is already running on this data. Stop it first.")
    _server_lock = lock


def get_or_create_collection(repo_id: str, embed_model: str | None = None) -> chromadb.Collection:
    """Get or create a Chroma collection for a given repo_id.

    `embed_model` records what built the vectors, so queries can refuse to mix models.
    """
    metadata = {"hnsw:space": "cosine"}
    if embed_model:
        metadata["embed_model"] = embed_model
    return _client.get_or_create_collection(name=repo_id, metadata=metadata)


# Held while collections are renamed, so name lookups never see the gap between
# the old index moving out and the new one moving in.
_NAMES_LOCK = RLock()


def get_collection(repo_id: str) -> chromadb.Collection:
    """Open an existing collection for reading. Never creates one."""
    with _NAMES_LOCK:
        try:
            return _client.get_collection(name=repo_id)
        except Exception as e:
            raise HTTPException(status_code=404, detail="Repo not indexed") from e


def collection_exists(repo_id: str) -> bool:
    """Check if a collection already exists without creating it."""
    with _NAMES_LOCK:
        try:
            _client.get_collection(name=repo_id)
            return True
        except Exception:
            return False


def drop_collection(name: str) -> None:
    with _NAMES_LOCK:
        if collection_exists(name):
            _client.delete_collection(name=name)


def drop_index(repo_id: str) -> None:
    """Delete a repo's index, including a replaced one still waiting for cleanup."""
    for name in (repo_id, f"{repo_id}_old"):
        try:
            drop_collection(name)
        except Exception as e:
            print(f"Warning: could not delete index {name}: {e!r}")


# How long a replaced index stays around for reads that already opened it.
OLD_INDEX_GRACE_SECONDS = 2.0


def swap_in(staging: str, repo_id: str) -> None:
    """Make `staging` the live collection for `repo_id`.

    The old index is moved aside, for drop_replaced_index to delete. If anything
    goes wrong in between, it is put back.
    """
    old = f"{repo_id}_old"
    with _NAMES_LOCK:
        had_old = collection_exists(repo_id)
        if had_old:
            drop_collection(old)
            _client.get_collection(name=repo_id).modify(name=old)
        try:
            _client.get_collection(name=staging).modify(name=repo_id)
        except Exception:
            if had_old:
                _client.get_collection(name=old).modify(name=repo_id)
            raise


def drop_replaced_index(repo_id: str) -> None:
    """Delete the index that swap_in moved aside, once reads in progress are done."""
    old = f"{repo_id}_old"
    if not collection_exists(old):
        return
    time.sleep(OLD_INDEX_GRACE_SECONDS)
    try:
        drop_collection(old)
    except Exception as e:
        print(f"Warning: could not delete the replaced index {old}: {e!r}")


def recover_swaps() -> None:
    """Startup only: settle any `_old` collection left by a crash mid-swap."""
    names = [c if isinstance(c, str) else c.name for c in _client.list_collections()]
    for old in names:
        if not old.endswith("_old"):
            continue
        live = old.removesuffix("_old")
        if live in names:
            drop_collection(old)
        else:
            _client.get_collection(name=old).modify(name=live)
