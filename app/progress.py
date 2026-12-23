from threading import Lock

from pydantic import BaseModel


class ProgressInfo(BaseModel):
    stage: str = "queued"
    percent: int = 0
    current_file: str | None = None
    files_processed: int = 0
    total_files: int = 0
    message: str = ""
    error: str | None = None


INDEXING_PROGRESS: dict[str, ProgressInfo] = {}
INDEXING_CANCELLED: set[str] = set()
PROGRESS_LOCK = Lock()


def set_progress(repo_id: str, **kwargs) -> None:
    with PROGRESS_LOCK:
        stage = kwargs.get("stage")
        if repo_id in INDEXING_CANCELLED and stage != "cancelled":
            return
        cur = INDEXING_PROGRESS.get(repo_id)
        data = cur.model_dump() if cur else {}
        data.update(kwargs)
        INDEXING_PROGRESS[repo_id] = ProgressInfo(**data)


def get_progress(repo_id: str) -> ProgressInfo | None:
    with PROGRESS_LOCK:
        return INDEXING_PROGRESS.get(repo_id)


def clear_progress(repo_id: str) -> None:
    with PROGRESS_LOCK:
        INDEXING_PROGRESS.pop(repo_id, None)


def cancel_repo(repo_id: str) -> None:
    with PROGRESS_LOCK:
        INDEXING_CANCELLED.add(repo_id)
        INDEXING_PROGRESS.pop(repo_id, None)


def clear_cancelled(repo_id: str) -> None:
    with PROGRESS_LOCK:
        INDEXING_CANCELLED.discard(repo_id)
        cur = INDEXING_PROGRESS.get(repo_id)
        if cur and cur.stage == "cancelled":
            INDEXING_PROGRESS.pop(repo_id, None)


def is_cancelled(repo_id: str) -> bool:
    with PROGRESS_LOCK:
        return repo_id in INDEXING_CANCELLED
