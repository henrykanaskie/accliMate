import glob
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock, RLock
from urllib.parse import urlparse

from fastapi import APIRouter
from constants import RepoId, clone_dir
from db import drop_index, get_client
from progress import INDEXING_PROGRESS, PROGRESS_LOCK, cancel_repo, is_cancelled

REGISTRY_PATH = "deps/projects.json"
_LOCK = Lock()
router = APIRouter()


def _read() -> list[dict]:
    if not os.path.exists(REGISTRY_PATH):
        return []
    try:
        with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def _write_atomic(data: list[dict]) -> None:
    os.makedirs("deps", exist_ok=True)
    tmp = REGISTRY_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, REGISTRY_PATH)


def upsert_project(repo_id: str, repo_url: str, chunk_count: int) -> None:
    with _LOCK:
        # Deleting cancels first and then takes this lock, so checking here means
        # a run that is just finishing cannot list a deleted project again.
        if is_cancelled(repo_id):
            return
        entries = [e for e in _read() if e.get("repo_id") != repo_id]
        entries.insert(0, {
            "repo_id": repo_id,
            "repo_url": repo_url,
            "indexed_at": datetime.now(timezone.utc).isoformat(),
            "chunk_count": chunk_count,
        })
        _write_atomic(entries)


def _sync_missing_from_chroma() -> None:
    """Backfill projects registry from existing non-empty Chroma collections.

    Some repos may exist in Chroma from older runs but not in projects.json.
    Those should still show up in Recent projects.
    """
    with _LOCK:
        entries = _read()
        known = {e.get("repo_id") for e in entries}
        now = datetime.now(timezone.utc).isoformat()
        changed = False

        try:
            collections = get_client().list_collections()
        except Exception:
            return

        for c in collections:
            name = c if isinstance(c, str) else getattr(c, "name", None)
            if not name or name in known:
                continue
            try:
                col = get_client().get_collection(name=name)
                n = int(col.count() or 0)
            except Exception:
                continue
            if n <= 0:
                continue
            if not os.path.exists(f"deps/{name}_files.json"):
                continue
            # URL is unknown for legacy entries; UI falls back to repo_id label.
            entries.insert(0, {
                "repo_id": name,
                "repo_url": "",
                "indexed_at": now,
                "chunk_count": n,
            })
            known.add(name)
            changed = True

        if changed:
            _write_atomic(entries)


def list_projects() -> list[dict]:
    _sync_missing_from_chroma()
    return sorted(_read(), key=lambda e: e.get("indexed_at", ""), reverse=True)


def _project_display_name(entry: dict) -> str:
    repo_url = str(entry.get("repo_url") or "").strip()
    if repo_url:
        try:
            p = urlparse(repo_url)
            path = (p.path or "").strip("/")
            if path:
                return path.removesuffix(".git")
        except Exception:
            pass
        return repo_url
    return "Unlabeled indexed repo"


# Diagrams and onboarding docs come from slow model calls that can outlive the
# index they describe. Each kind has a version per repo that moves on whenever
# its files are discarded. A writer notes the version before it starts, and its
# result is dropped if the version has changed since.
_GENERATED = {
    "diagrams": ("system.json", "system_flow.json", "subsystems"),
    "onboarding": ("onboarding",),
}
_versions: dict[tuple[str, str], int] = {}
_GENERATED_LOCK = RLock()


def generated_version(repo_id: str, kind: str) -> int:
    with _GENERATED_LOCK:
        return _versions.get((repo_id, kind), 0)


def write_generated(repo_id: str, kind: str, version: int, path: Path, text: str) -> bool:
    """Atomically write a generated file. Returns False if `version` is outdated."""
    with _GENERATED_LOCK:
        if generated_version(repo_id, kind) != version:
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
        return True


def _remove(path: str) -> None:
    try:
        shutil.rmtree(path) if os.path.isdir(path) else os.remove(path)
    except OSError:
        pass


def purge_generated(repo_id: str, *kinds: str) -> None:
    """Discard generated files of the given kinds (default: all of them)."""
    clone_dir(repo_id)  # refuses anything that is not a plain repo id
    with _GENERATED_LOCK:
        for kind in kinds or _GENERATED:
            _versions[(repo_id, kind)] = generated_version(repo_id, kind) + 1
            for name in _GENERATED[kind]:
                _remove(f"deps/{repo_id}_{name}")


def replace_overview(repo_id: str, version: int, path: Path, text: str) -> int | None:
    """Swap in a new architecture overview and discard every diagram made from
    the old one. Returns the new version, or None if `version` is outdated."""
    with _GENERATED_LOCK:
        if generated_version(repo_id, "diagrams") != version:
            return None
        new = path.with_name(path.name + ".tmp")
        new.write_text(text, encoding="utf-8")
        _versions[(repo_id, "diagrams")] = version + 1
        for name in _GENERATED["diagrams"]:
            if name != "system.json":  # replaced below, so readers never miss it
                _remove(f"deps/{repo_id}_{name}")
        os.replace(new, path)
        return version + 1


def delete_derived_files(repo_id: str) -> None:
    """Remove everything stored for a repo under deps/."""
    with _GENERATED_LOCK:
        purge_generated(repo_id)
        for path in glob.glob(f"deps/{repo_id}_*"):
            _remove(path)


@router.delete("/projects/{repo_id}")
def delete_project(repo_id: RepoId):
    clone_path = clone_dir(repo_id)
    cancel_repo(repo_id)
    with _LOCK:
        entries = [e for e in _read() if e.get("repo_id") != repo_id]
        _write_atomic(entries)
    # Remove Chroma collections and deps files if present
    drop_index(repo_id)
    delete_derived_files(repo_id)
    try:
        shutil.rmtree(clone_path)
    except OSError:
        pass
    return {"status": "deleted", "repo_id": repo_id}


def _get_indexing_status(repo_id: str) -> str:
    """Return 'indexing', 'error', or 'ready' based on in-memory progress."""
    with PROGRESS_LOCK:
        prog = INDEXING_PROGRESS.get(repo_id)
    if prog is None:
        return "ready"
    if prog.stage == "cancelled":
        return "ready"
    if prog.stage == "error":
        return "error"
    if prog.stage == "done":
        return "ready"
    return "indexing"


@router.get("/projects")
def get_projects():
    projects = list_projects()
    enriched: list[dict] = []
    for p in projects:
        item = dict(p)
        item["display_name"] = _project_display_name(item)
        item["has_repo_url"] = bool((item.get("repo_url") or "").strip())
        item["status"] = _get_indexing_status(item["repo_id"])
        enriched.append(item)

    # Include in-flight indexing jobs not yet in the registry
    known_ids = {p["repo_id"] for p in enriched}
    with PROGRESS_LOCK:
        for repo_id, prog in INDEXING_PROGRESS.items():
            if repo_id in known_ids:
                continue
            if prog.stage in ("done", "error", "cancelled"):
                continue
            enriched.insert(0, {
                "repo_id": repo_id,
                "repo_url": "",
                "indexed_at": datetime.now(timezone.utc).isoformat(),
                "chunk_count": 0,
                "display_name": "Indexing...",
                "has_repo_url": False,
                "status": "indexing",
            })

    return {"projects": enriched}
