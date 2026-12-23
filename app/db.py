from threading import RLock

import chromadb
from fastapi import HTTPException

# Persistent client — data survives restarts
_client = chromadb.PersistentClient(path="./chroma_data")


def get_client() -> chromadb.Client:
    return _client


def get_or_create_collection(repo_id: str) -> chromadb.Collection:
    """Get or create a Chroma collection for a given repo_id."""
    return _client.get_or_create_collection(
        name=repo_id,
        metadata={"hnsw:space": "cosine"},
    )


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


def swap_in(staging: str, repo_id: str) -> None:
    """Make `staging` the live collection for `repo_id`.

    The old index is moved aside and only deleted once the new one is live. If
    anything goes wrong in between, the old index is put back.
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
