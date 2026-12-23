import glob
import hashlib
import json
import os
import shutil
import stat
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, HTTPException
from llama_index.core import Document
from llama_index.core.node_parser import CodeSplitter
from pydantic import BaseModel

from constants import (
    AST_LANGUAGES,
    DATA_EXTENSIONS,
    EMBED_MODEL,
    EMBED_MODEL_REVISION,
    EXCLUDE_DIRS,
    EXCLUDE_EXTENSIONS,
    INCLUDE_EXTENSIONS,
    LANGUAGE_MAP,
    MAX_DATA_SAMPLE_CHARS,
    RepoId,
    clone_dir,
)
from db import (
    collection_exists,
    drop_collection,
    drop_index,
    drop_replaced_index,
    get_client,
    get_collection,
    get_or_create_collection,
    recover_swaps,
    swap_in,
)
from deps_builder import build_dependency_graph
from files import save_sources
from progress import (
    begin_run,
    clear_progress,
    end_run,
    get_progress,
    is_cancelled,
    set_progress,
)
from projects import delete_derived_files, purge_generated, upsert_project


def _force_remove_readonly(func, path, _exc_info):
    """rmtree onerror handler — restores owner access and retries.

    Required on Windows where git marks files inside .git/objects/pack/ as
    read-only, causing PermissionError on shutil.rmtree. Harmless on POSIX.
    """
    try:
        if not os.path.islink(path):  # chmod would change the link's target
            os.chmod(path, stat.S_IRWXU)
        func(path)
    except Exception:
        pass


def _rmtree(path: str) -> None:
    shutil.rmtree(path, onerror=_force_remove_readonly)
    if os.path.isdir(path):
        # The first pass may only have made a folder readable again.
        shutil.rmtree(path, onerror=_force_remove_readonly)


router = APIRouter()


class IndexRequest(BaseModel):
    repo_url: str
    force: bool = False


def validate_url(repo_url: str) -> None:
    """Raise HTTPException if URL is not a valid public GitHub/GitLab URL."""
    if "@" in repo_url:
        raise HTTPException(status_code=400, detail="Auth required — only public repos supported")
    if not (repo_url.startswith("https://github.com/") or repo_url.startswith("https://gitlab.com/")):
        raise HTTPException(status_code=400, detail="Invalid URL — only public GitHub/GitLab URLs accepted")


def get_repo_id(repo_url: str) -> str:
    return hashlib.md5(repo_url.encode()).hexdigest()


def clone_repo(repo_url: str, repo_id: str) -> str:
    """
    Clone repo to clones/{repo_id}/ with depth=1.
    Returns the clone path. Raises HTTPException on failure.
    Always call cleanup_clone(repo_id) in a finally block after calling this.
    """
    clone_path = clone_dir(repo_id)
    timeout = int(os.getenv("CLONE_TIMEOUT_SECONDS", "600"))

    if os.path.exists(clone_path):
        _rmtree(clone_path)

    # GIT_TERMINAL_PROMPT=0 ensures private repos fail fast on auth instead of
    # blocking on a credential prompt until the timeout fires.
    # Only public repos are supported, so git also gets none of the user's saved
    # credentials: no config files (helpers, URL rewrites, auth headers), no
    # askpass programs, and a HOME without a .netrc.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update({
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_LFS_SKIP_SMUDGE": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_ASKPASS": "",
        "SSH_ASKPASS": "",
        "GIT_ALLOW_PROTOCOL": "https",
        "HOME": os.path.abspath("clones"),
    })

    try:
        result = subprocess.run(
            ["git", "-c", "credential.helper=", "clone", "--depth", "1", repo_url, clone_path],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired:
        _rmtree(clone_path)
        raise HTTPException(status_code=408, detail=f"Clone timed out after {timeout}s")
    except FileNotFoundError:
        raise HTTPException(status_code=500, detail="git executable not found on PATH")

    if result.returncode != 0:
        _rmtree(clone_path)
        stderr = (result.stderr or "").strip()
        auth_markers = (
            "Authentication",
            "could not read Username",
            "terminal prompts disabled",
            "Repository not found",
        )
        if any(marker in stderr for marker in auth_markers):
            raise HTTPException(status_code=400, detail="Auth required — only public repos supported")
        raise HTTPException(status_code=500, detail=f"Clone failed: {stderr}")

    return clone_path


def cleanup_clone(repo_id: str) -> None:
    """Delete the clone directory. Always call this in a finally block."""
    clone_path = clone_dir(repo_id)
    if os.path.exists(clone_path):
        _rmtree(clone_path)


def collect_files(clone_path: str) -> list[dict]:
    """
    Walk clone_path and return list of { path, rel_path, language }.
    rel_path is relative to clone_path with no leading slash, forward-slash separated.
    Raises HTTPException 400 if file count exceeds MAX_FILES_PER_REPO.
    """
    max_files = int(os.getenv("MAX_FILES_PER_REPO", "2000"))
    root = Path(clone_path)
    real_root = root.resolve()
    collected: list[dict] = []

    # Files with no extension that are still worth indexing
    include_names = {
        "Dockerfile", "Makefile", "Procfile", "Gemfile",
        ".gitignore", ".dockerignore", ".env.example",
    }

    for file_path in root.rglob("*"):
        # A cloned symlink can point anywhere on this machine. Never follow one.
        if file_path.is_symlink() or not file_path.resolve().is_relative_to(real_root):
            continue
        if not file_path.is_file():
            continue
        if any(part in EXCLUDE_DIRS for part in file_path.parts):
            continue
        if file_path.suffix.lower() in EXCLUDE_EXTENSIONS:
            continue
        rel_path = file_path.relative_to(root).as_posix()
        is_code = file_path.suffix in INCLUDE_EXTENSIONS
        key = file_path.suffix.lower() if file_path.suffix else file_path.name.lower()
        language = LANGUAGE_MAP.get(key, "text")
        collected.append({
            "path": str(file_path),
            "rel_path": rel_path,
            "language": language,
            "is_code": is_code,
        })

    if len(collected) > max_files:
        raise HTTPException(
            status_code=400,
            detail=f"Repo too large — {len(collected)} files exceeds limit of {max_files}",
        )
    return collected


def _compute_line_range(content: str, chunk_text: str, fallback_end: int) -> tuple[int, int]:
    """Locate chunk_text inside content and return (start_line, end_line), 1-indexed inclusive.

    Falls back to (1, fallback_end) if the chunk cannot be located (e.g. whitespace
    drift). Beats trusting CodeSplitter metadata, which doesn't populate line numbers.
    """
    offset = content.find(chunk_text)
    if offset < 0:
        return 1, fallback_end
    start_line = content.count("\n", 0, offset) + 1
    end_line = start_line + chunk_text.count("\n")
    return start_line, end_line


def _raw_text_chunks(
    content: str, file_info: dict, chunk_lines: int = 40, overlap: int = 5
) -> list[dict]:
    """Split plain text into overlapping line-based chunks."""
    lines = content.splitlines()
    chunks: list[dict] = []
    start = 0
    while start < len(lines):
        end = min(start + chunk_lines, len(lines))
        chunk_text = "\n".join(lines[start:end])
        if chunk_text.strip():
            chunks.append({
                "text": chunk_text,
                "file_path": file_info["rel_path"],
                "language": file_info["language"],
                "is_code": file_info.get("is_code", False),
                "start_line": start + 1,
                "end_line": end,
            })
        start += chunk_lines - overlap
    return chunks


def _sample_data_file(content: str, file_info: dict) -> list[dict]:
    """Create a sampled preview chunk for large data files (.csv, .json)."""
    ext = Path(file_info["path"]).suffix
    lines = content.splitlines()
    total = len(lines)

    if ext == ".csv":
        # Keep header + first rows + last rows, up to the char budget
        header = lines[:1]
        sample_lines = header
        remaining = MAX_DATA_SAMPLE_CHARS - len(sample_lines[0]) if sample_lines else MAX_DATA_SAMPLE_CHARS
        # First N rows
        head_rows = []
        chars = 0
        for line in lines[1:min(30, total)]:
            if chars + len(line) > remaining // 2:
                break
            head_rows.append(line)
            chars += len(line) + 1
        # Last few rows
        tail_rows = []
        chars = 0
        for line in reversed(lines[max(30, total - 10):]):
            if chars + len(line) > remaining // 2:
                break
            tail_rows.insert(0, line)
            chars += len(line) + 1

        sample_lines = header + head_rows
        if tail_rows and total > 30:
            sample_lines.append(f"… ({total - len(head_rows) - len(tail_rows) - 1} rows omitted)")
            sample_lines.extend(tail_rows)

        text = "\n".join(sample_lines)
    elif ext == ".json":
        if len(content) <= MAX_DATA_SAMPLE_CHARS:
            text = content
        else:
            text = content[:MAX_DATA_SAMPLE_CHARS] + f"\n… [truncated, {len(content)} chars total]"
    else:
        text = content[:MAX_DATA_SAMPLE_CHARS]

    if not text.strip():
        return []

    return [{
        "text": text,
        "file_path": file_info["rel_path"],
        "language": file_info["language"],
        "is_code": file_info.get("is_code", False),
        "start_line": 1,
        "end_line": min(total, text.count("\n") + 1),
    }]


def _chunk_one_file(file_info: dict) -> list[dict]:
    """Chunk a single file. Pure function — safe to run concurrently across files.

    Returns [] on read/parse failure (logged). No shared mutable state, no
    progress writes — callers aggregate the per-file lists.
    """
    try:
        with open(file_info["path"], "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        if not content.strip():
            return []

        ext = Path(file_info["path"]).suffix
        language = file_info["language"]

        # Large data files → sample instead of full chunking
        if ext in DATA_EXTENSIONS and len(content) > MAX_DATA_SAMPLE_CHARS:
            return _sample_data_file(content, file_info)

        # AST-aware chunking for supported code languages
        if language in AST_LANGUAGES:
            try:
                splitter = CodeSplitter(
                    language=language,
                    chunk_lines=40,
                    chunk_lines_overlap=5,
                    max_chars=1500,
                )
                doc = Document(text=content)
                nodes = splitter.get_nodes_from_documents([doc])

                total_lines = len(content.splitlines())
                out: list[dict] = []
                for node in nodes:
                    start_line, end_line = _compute_line_range(content, node.text, total_lines)
                    out.append({
                        "text": node.text,
                        "file_path": file_info["rel_path"],
                        "language": language,
                        "is_code": file_info.get("is_code", True),
                        "start_line": int(start_line),
                        "end_line": int(end_line),
                    })
                return out
            except Exception as e:
                print(f"AST parse failed for {file_info['rel_path']}: {e} — falling back to raw text")

        # Raw text chunking (non-code files, or code files that failed AST)
        return _raw_text_chunks(content, file_info)
    except Exception as e:
        print(f"Warning: skipping {file_info['rel_path']}: {e}")
        return []


def chunk_files(
    files: list[dict],
    max_workers: int | None = None,
    progress_repo_id: str | None = None,
) -> list[dict]:
    """Chunk all collected files for embedding and storage.

    Runs `_chunk_one_file` concurrently across a small thread pool. Tree-sitter
    releases the GIL during native parsing and file I/O does too, so threads
    scale here. `executor.map` preserves input order so the resulting chunk
    list is deterministic — required for stable first-wins dedup in
    `embed_and_store`.

    Three strategies (per file):
    1. Sampled preview for large data files (.csv, .json)
    2. AST-aware splitting for supported code languages
    3. Raw text chunking as fallback (non-code files or AST parse failures)
    """
    if not files:
        return []
    workers = max_workers or min(8, (os.cpu_count() or 4))
    chunks: list[dict] = []
    total = len(files)
    processed = 0
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="chunk") as ex:
        for file_chunks in ex.map(_chunk_one_file, files):
            chunks.extend(file_chunks)
            processed += 1
            if progress_repo_id:
                # Keep this metric anchored to source files, never chunks.
                pct = 30 + int(10 * processed / max(1, total))
                set_progress(
                    progress_repo_id,
                    stage="chunking",
                    percent=min(40, pct),
                    files_processed=processed,
                    total_files=total,
                )
    return chunks


_EMBED_BATCH_SIZE = 128


def _chunk_id(repo_id: str, chunk: dict) -> str:
    """Deterministic, collision-resistant chunk ID.

    Spec format is `{repo_id}_{file_path}_{start_line}`, but multiple chunks can
    legitimately share (file_path, start_line) — overlap windows, or fallback line
    numbers. We append an 8-char hash of the chunk body so re-runs produce the
    same ID while collisions don't break Chroma's unique-id constraint.
    """
    body = f"{chunk['file_path']}|{chunk['start_line']}|{chunk['end_line']}|{chunk['text']}"
    suffix = hashlib.md5(body.encode()).hexdigest()[:8]
    return f"{repo_id}_{chunk['file_path']}_{chunk['start_line']}_{suffix}"


def _get_embed_model():
    """Return the code embedding model (Salesforce CodeT5+, runs locally).

    Falls back to all-MiniLM-L6-v2 if CodeT5+ fails to load.
    """
    from transformers import AutoModel, AutoTokenizer
    import torch

    try:
        _tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL, revision=EMBED_MODEL_REVISION, trust_remote_code=True)
        _model = AutoModel.from_pretrained(EMBED_MODEL, revision=EMBED_MODEL_REVISION, trust_remote_code=True)
        _model.eval()

        class _CodeT5Adapter:
            def get_text_embedding_batch(self, texts: list[str]) -> list[list[float]]:
                inputs = _tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
                with torch.no_grad():
                    outputs = _model(**inputs)
                return outputs.tolist()

        print("Embed: using Salesforce/codet5p-110m-embedding")
        return _CodeT5Adapter(), "codet5p"
    except Exception as e:
        print(f"Warning: CodeT5+ failed to load ({e!r}), falling back to all-MiniLM-L6-v2")

    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
    _st_fn = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

    class _FallbackAdapter:
        def get_text_embedding_batch(self, texts: list[str]) -> list[list[float]]:
            return _st_fn(texts)

    print("Embed: using fallback all-MiniLM-L6-v2")
    return _FallbackAdapter(), "local"


def _staging_name(repo_id: str) -> str:
    return f"{repo_id}_staging"


def _write_new_json(repo_id: str, kind: str, data) -> tuple[str, str]:
    """Write deps/ data beside the live file. Returns (temporary, final) paths."""
    os.makedirs("deps", exist_ok=True)
    tmp, final = f"deps/{repo_id}_{kind}.new.json", f"deps/{repo_id}_{kind}.json"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    return tmp, final


def recover_runs() -> None:
    """Startup only: finish or undo index runs that a crash interrupted.

    A run writes its deps/ files as *.new.* while its staging collection exists,
    and the swap renames that collection away. So leftover files belong to the
    live index if the staging collection is gone, and to an unfinished run if not.
    """
    recover_swaps()
    for tmp in glob.glob("deps/*.new.*"):
        repo_id = os.path.basename(tmp).split("_")[0]
        if collection_exists(repo_id) and not collection_exists(_staging_name(repo_id)):
            purge_generated(repo_id)
            os.replace(tmp, tmp.replace(".new.", "."))
        else:
            os.remove(tmp)
    for c in get_client().list_collections():
        name = c if isinstance(c, str) else c.name
        if name.endswith("_staging"):
            drop_collection(name)


def embed_and_store(
    chunks: list[dict],
    repo_id: str,
    _progress_repo: str | None = None,
    collection_name: str | None = None,
) -> int:
    """Embed chunks in batches and write to the repo's Chroma collection. Returns total stored.

    `collection_name` overrides the target collection (used to build a new index
    beside the live one).
    """
    if not chunks:
        return 0

    # CodeSplitter's overlap windows can emit byte-identical chunks for the same
    # file, which collide on _chunk_id and trigger Chroma's unique-id constraint.
    # Identical chunks carry no extra signal, so drop the dupes.
    seen_ids: set[str] = set()
    deduped: list[dict] = []
    for c in chunks:
        cid = _chunk_id(repo_id, c)
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        deduped.append(c)
    chunks = deduped

    embed_model, provider = _get_embed_model()
    collection = get_or_create_collection(collection_name or repo_id, embed_model=provider)
    total_stored = 0
    file_chunk_totals: dict[str, int] = {}
    for c in chunks:
        fp = c["file_path"]
        file_chunk_totals[fp] = file_chunk_totals.get(fp, 0) + 1
    file_chunk_done: dict[str, int] = {}
    files_completed = 0
    total_files = len(file_chunk_totals)

    for i in range(0, len(chunks), _EMBED_BATCH_SIZE):
        if _progress_repo and is_cancelled(_progress_repo):
            raise HTTPException(status_code=499, detail="Indexing cancelled")
        batch = chunks[i:i + _EMBED_BATCH_SIZE]
        texts = [c["text"] for c in batch]

        embeddings = None
        max_attempts = 6 if provider == "nomic" else 2
        for attempt in range(max_attempts):
            try:
                embeddings = embed_model.get_text_embedding_batch(texts)
                break
            except Exception as e:
                if attempt == max_attempts - 1:
                    raise
                wait = min(90.0, 3.0 * (2 ** attempt))
                err_s = str(e).lower()
                if "503" in err_s or "429" in err_s or "retry" in err_s:
                    wait = min(120.0, wait * 1.5)
                print(
                    f"Warning: embed batch retry {attempt + 1}/{max_attempts} "
                    f"after {e!r}; sleeping {wait:.0f}s"
                )
                time.sleep(wait)

        ids = [_chunk_id(repo_id, c) for c in batch]
        metadatas = [{
            "file_path": c["file_path"],
            "language": c["language"],
            "start_line": int(c["start_line"]),
            "end_line": int(c["end_line"]),
            "content_type": "code" if c.get("is_code", True) else "doc",
        } for c in batch]

        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        total_stored += len(batch)
        for c in batch:
            fp = c["file_path"]
            file_chunk_done[fp] = file_chunk_done.get(fp, 0) + 1
            if file_chunk_done[fp] == file_chunk_totals[fp]:
                files_completed += 1

        if _progress_repo:
            pct = 40 + int(55 * (i + len(batch)) / max(1, len(chunks)))
            set_progress(
                _progress_repo,
                stage="embedding",
                percent=min(95, pct),
                files_processed=files_completed,
                total_files=total_files,
                current_file=batch[0]["file_path"],
            )

    return total_stored


def _run_pipeline(repo_id: str, repo_url: str) -> None:
    clone_path: str | None = None
    staging = _staging_name(repo_id)
    new_files: list[tuple[str, str]] = []
    try:
        def _raise_if_cancelled() -> None:
            if is_cancelled(repo_id):
                raise HTTPException(status_code=499, detail="Indexing cancelled")

        _raise_if_cancelled()
        drop_collection(staging)  # left over from a crashed run
        set_progress(repo_id, stage="cloning", percent=5, message="Cloning repository...", error=None)
        clone_path = clone_repo(repo_url, repo_id)

        _raise_if_cancelled()
        set_progress(repo_id, stage="collecting", percent=18, message="Scanning files...")
        files = collect_files(clone_path)
        set_progress(repo_id, total_files=len(files), percent=25)

        # Branch parallelism: chunk+embed runs concurrently with dep graph build.
        # Both consume `files` read-only and produce separate outputs (Chroma vs
        # the graph saved below). The dep graph branch shadows under embedding
        # on most repos. Only the chunk/embed branch sets `stage` to avoid
        # user-visible label flapping.
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="branch") as branches:
            def _chunk_embed_branch() -> int:
                _raise_if_cancelled()
                set_progress(
                    repo_id,
                    stage="chunking",
                    percent=30,
                    message="Chunking source...",
                    files_processed=0,
                    total_files=len(files),
                )
                chunks = chunk_files(files, progress_repo_id=repo_id)
                _raise_if_cancelled()
                set_progress(repo_id, stage="embedding", percent=40, message="Embedding chunks...")
                return embed_and_store(
                    chunks, repo_id, _progress_repo=repo_id, collection_name=staging
                )

            def _deps_branch() -> dict:
                return build_dependency_graph(files)

            chunk_future = branches.submit(_chunk_embed_branch)
            deps_future = branches.submit(_deps_branch)

            # Drain both futures, then re-raise the first error so a failure in
            # one branch isn't silently lost while the other completes.
            chunk_err: BaseException | None = None
            deps_err: BaseException | None = None
            chunk_count = 0
            try:
                chunk_count = chunk_future.result()
            except BaseException as e:
                chunk_err = e
            try:
                deps = deps_future.result()
            except BaseException as e:
                deps_err = e
            if chunk_err is not None:
                raise chunk_err
            if deps_err is not None:
                raise deps_err

        _raise_if_cancelled()
        set_progress(
            repo_id,
            stage="finalizing",
            percent=96,
            message="Finalizing...",
            files_processed=len(files),
            total_files=len(files),
        )
        # The new index is complete: swap it in for the old one. Everything that
        # can fail for lack of disk space is written before the swap.
        if not collection_exists(staging) and chunk_count == 0:
            get_or_create_collection(staging)  # an empty repo has not created it yet
        if get_collection(staging).count() != chunk_count:
            raise RuntimeError("The new index is incomplete, so the old one was kept.")
        new_files.append(_write_new_json(repo_id, "deps", deps))
        new_files.append(_write_new_json(repo_id, "files", [f["rel_path"] for f in files]))
        sources = (f"deps/{repo_id}_source.new.db", f"deps/{repo_id}_source.db")
        new_files.append(sources)
        save_sources(sources[0], files)
        _raise_if_cancelled()
        swap_in(staging, repo_id)
        purge_generated(repo_id)  # diagrams and docs that describe the old index
        for tmp, final in new_files:
            os.replace(tmp, final)
        drop_replaced_index(repo_id)

        _raise_if_cancelled()

        # Onboarding phase 1: cheap, verified pass. Builds the component map
        # and writes deterministic skeleton docs so the user has something
        # grounded the moment indexing finishes. Failures here are logged
        # but never block the indexing-done state — onboarding is bonus.
        set_progress(
            repo_id,
            stage="onboarding",
            percent=98,
            message="Building onboarding docs...",
            files_processed=len(files),
            total_files=len(files),
        )
        from onboarding import run_cheap_sync, schedule_rag_background
        run_cheap_sync(repo_id)

        upsert_project(repo_id, repo_url, chunk_count)
        _raise_if_cancelled()
        set_progress(
            repo_id,
            stage="done",
            percent=100,
            message=f"{chunk_count} chunks",
            files_processed=len(files),
            total_files=len(files),
        )

        # Onboarding phase 2: silent RAG enrichment. Runs in a daemon thread
        # so this function returns immediately. Each artifact is written
        # atomically over the cheap version, so a user reading mid-pass
        # always sees a consistent file.
        schedule_rag_background(repo_id)
    except Exception as e:
        # Deleting the project removes files this run is using, so a cancelled run
        # can stop on any kind of error.
        if is_cancelled(repo_id):
            # Only deleting the project cancels a run, so nothing should remain.
            drop_index(repo_id)
            delete_derived_files(repo_id)
            set_progress(repo_id, stage="cancelled", percent=0, message="Cancelled", error=None)
            return
        set_progress(repo_id, stage="error", error=str(getattr(e, "detail", None) or e))
    finally:
        # Files before the staging collection: recover_runs relies on that order.
        for tmp, _ in new_files:
            if os.path.exists(tmp):
                os.remove(tmp)
        try:
            drop_collection(staging)
        except Exception:
            pass
        try:
            if clone_path:
                cleanup_clone(repo_id)
        finally:
            end_run(repo_id)


@router.post("/index")
async def index_repo(request: IndexRequest, background_tasks: BackgroundTasks):
    validate_url(request.repo_url)
    repo_id = get_repo_id(request.repo_url)

    # Claim the repo before looking at any stored state, so a repeat submit can
    # never touch the data of a run that is already in flight.
    claim = begin_run(repo_id)
    if claim == "running":
        return {"repo_id": repo_id, "status": "indexing"}
    if claim == "stopping":
        raise HTTPException(
            status_code=409,
            detail="The previous indexing run for this repo is still stopping. Try again in a moment.",
        )

    try:
        # Already indexed: only short-circuit when BOTH collection and files.json exist.
        # If files.json is missing the previous run failed partway; fall through to re-index.
        if not request.force and collection_exists(repo_id) and os.path.exists(f"deps/{repo_id}_files.json"):
            n = get_collection(repo_id).count()
            if n > 0:
                upsert_project(repo_id, request.repo_url, n)
                clear_progress(repo_id)
                end_run(repo_id)
                return {
                    "repo_id": repo_id,
                    "status": "already_indexed",
                    "chunk_count": n,
                }
    except Exception:
        clear_progress(repo_id)
        end_run(repo_id)
        raise

    # Any existing index stays in place until the new one is complete.
    background_tasks.add_task(_run_pipeline, repo_id, request.repo_url)
    return {"repo_id": repo_id, "status": "indexing"}


@router.get("/index/progress/{repo_id}")
def get_index_progress(repo_id: RepoId):
    if is_cancelled(repo_id):
        return {
            "stage": "cancelled",
            "percent": 0,
            "message": "cancelled",
            "current_file": None,
            "files_processed": 0,
            "total_files": 0,
            "error": None,
        }
    p = get_progress(repo_id)
    if p:
        return p.model_dump()
    if collection_exists(repo_id) and get_collection(repo_id).count() > 0:
        return {
            "stage": "done",
            "percent": 100,
            "message": "already indexed",
            "current_file": None,
            "files_processed": 0,
            "total_files": 0,
            "error": None,
        }
    raise HTTPException(status_code=404, detail="Unknown repo_id")


@router.get("/status/{repo_id}")
def get_status(repo_id: RepoId):
    if not collection_exists(repo_id):
        raise HTTPException(status_code=404, detail="Repo not found")
    return {"repo_id": repo_id, "indexed": True}
