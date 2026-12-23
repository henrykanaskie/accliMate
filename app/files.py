"""GET /files/{repo_id}, GET /file/{repo_id}, and GET /architecture/{repo_id} endpoints.

File content comes from the text saved in deps/{repo_id}_source.db at ingestion
time, since the clone is not kept on disk. Repos indexed before that existed
fall back to rebuilding the file from its Chroma chunks.
"""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

from fastapi import APIRouter, HTTPException

from constants import RepoId
from db import collection_exists, get_collection

router = APIRouter()


@router.get("/files/{repo_id}")
def list_files(repo_id: RepoId):
    if not collection_exists(repo_id):
        raise HTTPException(status_code=404, detail="Repo not indexed")

    list_path = f"deps/{repo_id}_files.json"
    if not os.path.exists(list_path):
        raise HTTPException(status_code=404, detail="File list not found — re-index the repo")

    with open(list_path, "r", encoding="utf-8") as f:
        return {"repo_id": repo_id, "files": json.load(f)}


# Longer files are cut here so one huge data file cannot freeze the viewer.
MAX_SOURCE_CHARS = 500_000


def save_sources(db_path: str, files: list[dict]) -> None:
    """Save the text of every collected file. See collect_files for the shape."""
    if os.path.exists(db_path):
        os.remove(db_path)
    with closing(sqlite3.connect(db_path)) as con, con:
        con.execute("CREATE TABLE source (path TEXT PRIMARY KEY, language TEXT, content TEXT, truncated INTEGER)")
        for f in files:
            try:
                with open(f["path"], "r", encoding="utf-8", errors="ignore") as fh:
                    content = fh.read(MAX_SOURCE_CHARS + 1)
                truncated = len(content) > MAX_SOURCE_CHARS
                if truncated:
                    content = content[:MAX_SOURCE_CHARS]
                    content = content[:content.rfind("\n") + 1] or content
                con.execute(
                    "INSERT INTO source VALUES (?, ?, ?, ?)",
                    (f["rel_path"], f["language"], content, truncated),
                )
            except (OSError, UnicodeEncodeError) as e:
                print(f"Warning: source not saved for {f['rel_path']!r}: {e}")


def _read_source(repo_id: str, path: str) -> dict | None:
    db_path = os.path.abspath(f"deps/{repo_id}_source.db")
    if not os.path.exists(db_path):
        return None
    with closing(sqlite3.connect(f"{Path(db_path).as_uri()}?mode=ro", uri=True)) as con:
        row = con.execute(
            "SELECT language, content, truncated FROM source WHERE path = ?", (path,)
        ).fetchone()
    if row is None:
        return None
    language, content, truncated = row
    return {
        "file_path": path,
        "language": language,
        "content": content,
        "line_count": len(content.splitlines()),
        "notice": "Only the start of this large file is shown." if truncated else None,
    }


def reconstruct_file(repo_id: str, path: str) -> dict | None:
    """Return a file's content as indexed, or None if not found.

    Shape: {file_path, language, content, line_count, notice}. `notice` is a
    warning for the reader when the content is not the exact full file.
    """
    saved = _read_source(repo_id, path)
    if saved is not None:
        return saved

    collection = get_collection(repo_id)
    results = collection.get(
        where={"file_path": path},
        limit=10000,
        include=["documents", "metadatas"],
    )
    docs = results.get("documents") or []
    metas = results.get("metadatas") or []
    if not docs:
        return None

    lines_by_num: dict[int, str] = {}
    for doc, meta in zip(docs, metas):
        start = int(meta.get("start_line", 1))
        for i, line in enumerate(doc.splitlines()):
            line_num = start + i
            lines_by_num.setdefault(line_num, line)

    # Fill gaps so viewer line numbers match real file line numbers.
    if lines_by_num:
        max_line = max(lines_by_num)
        content = "\n".join(lines_by_num.get(n, "") for n in range(1, max_line + 1))
    else:
        content = ""
    language = metas[0].get("language", "unknown") if metas else "unknown"
    return {
        "file_path": path,
        "language": language,
        "content": content,
        "line_count": len(lines_by_num),
        "notice": "Rebuilt from search chunks, so some lines may be wrong or missing. Re-index the repo to fix this.",
    }


@router.get("/file/{repo_id}")
def get_file_content(repo_id: RepoId, path: str):
    """Return one file's content.

    `path` is a query parameter, e.g. /file/{repo_id}?path=auth/login.py
    """
    if not collection_exists(repo_id):
        raise HTTPException(status_code=404, detail="Repo not indexed")
    result = reconstruct_file(repo_id, path)
    if result is None:
        raise HTTPException(status_code=404, detail="File not found")
    return {k: result[k] for k in ("file_path", "language", "content", "notice")}


_EXT_TO_LANGUAGE = {
    ".py": "python", ".js": "javascript", ".ts": "typescript",
    ".tsx": "tsx", ".jsx": "javascript", ".go": "go",
    ".rs": "rust", ".java": "java", ".cpp": "cpp", ".cs": "c_sharp",
}


def _count_folders(node: dict) -> int:
    """Recursively count folder nodes (including the given node if it's a folder)."""
    if node["type"] == "file":
        return 0
    return 1 + sum(_count_folders(c) for c in node.get("children", []))


def build_file_tree(all_files: list[str]) -> dict:
    """Build a nested folder/file tree dict from a flat file list."""
    root = {"id": "/", "name": "/", "type": "folder", "children": []}

    def get_or_create_folder(start: dict, folder_path: str) -> dict:
        parts = folder_path.split("/")
        current = start
        accumulated = ""
        for part in parts:
            accumulated = f"{accumulated}/{part}".lstrip("/")
            existing = next(
                (c for c in current["children"]
                 if c["type"] == "folder" and c["name"] == part),
                None,
            )
            if existing is None:
                existing = {"id": accumulated, "name": part, "type": "folder", "children": []}
                current["children"].append(existing)
            current = existing
        return current

    for file_path in sorted(all_files):
        parts = file_path.split("/")
        filename = parts[-1]
        ext = Path(filename).suffix
        language = _EXT_TO_LANGUAGE.get(ext, "unknown")
        file_node = {"id": file_path, "name": filename, "type": "file", "language": language}

        if len(parts) == 1:
            root["children"].append(file_node)
        else:
            folder_path = "/".join(parts[:-1])
            folder_node = get_or_create_folder(root, folder_path)
            folder_node["children"].append(file_node)

    def sort_children(node: dict) -> None:
        if node["type"] != "folder":
            return
        node["children"].sort(key=lambda c: (0 if c["type"] == "folder" else 1, c["name"]))
        for child in node["children"]:
            sort_children(child)

    sort_children(root)
    return root


@router.get("/architecture/{repo_id}")
def get_architecture(repo_id: RepoId):
    """
    Return the physical folder/file tree of the repo.
    Edges represent containment: a folder contains files and subfolders.
    Built from the flat file list saved at ingestion time — no AST parsing.
    """
    if not collection_exists(repo_id):
        raise HTTPException(status_code=404, detail="Repo not indexed")

    files_path = f"deps/{repo_id}_files.json"
    if not os.path.exists(files_path):
        raise HTTPException(status_code=404, detail="File list not found — re-index the repo")

    with open(files_path, "r", encoding="utf-8") as f:
        all_files = json.load(f)

    root = build_file_tree(all_files)

    total_files = len(all_files)
    total_folders = _count_folders(root) - 1

    return {
        "repo_id": repo_id,
        "tree": root,
        "total_files": total_files,
        "total_folders": total_folders,
    }
