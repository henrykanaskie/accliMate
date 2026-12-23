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
# Repos whose pipeline has been queued and has not exited yet. Outlives a cancel,
# which only asks the pipeline to stop at its next checkpoint.
ACTIVE_RUNS: set[str] = set()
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


def begin_run(repo_id: str) -> str:
    """Atomically claim the repo for one pipeline run.

    Returns "started", "running" if a live run already has it, or "stopping" if
    a cancelled or finished run has not finished cleaning up.
    """
    with PROGRESS_LOCK:
        if repo_id in ACTIVE_RUNS:
            cur = INDEXING_PROGRESS.get(repo_id)
            if repo_id in INDEXING_CANCELLED or cur is None or cur.stage in ("done", "error", "cancelled"):
                return "stopping"
            return "running"
        ACTIVE_RUNS.add(repo_id)
        INDEXING_CANCELLED.discard(repo_id)
        INDEXING_PROGRESS[repo_id] = ProgressInfo(message="Queued")
        return "started"


def end_run(repo_id: str) -> None:
    with PROGRESS_LOCK:
        ACTIVE_RUNS.discard(repo_id)


def is_cancelled(repo_id: str) -> bool:
    with PROGRESS_LOCK:
        return repo_id in INDEXING_CANCELLED
