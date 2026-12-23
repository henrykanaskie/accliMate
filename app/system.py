"""System architecture diagram (cached per repo) + narrative step generation.

GET /system/{repo_id}
    Returns a logical component diagram of the indexed repo — components
    (frontend/backend/db/external/etc.) and directed edges with labels.
    Generated once by Nemotron from a sample of code chunks, cached to
    deps/{repo_id}_system.json for all subsequent calls.

POST /narrative/{repo_id}  body: {question: str}
    Returns an ordered list of narrative "steps" that step-through-animate
    the cached system diagram to answer the user's question. Each step has:
        narration   — 1–3 sentences
        highlight   — component ids to pulse
        animate     — optional {edge, label} data-flow animation
        citations   — file_path + start_line list
    Uses the existing RAG retrieval pipeline (embed -> Chroma -> rerank)
    plus the cached system diagram as additional context.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from constants import RepoId
from db import collection_exists, get_collection
from llm import get_llm, iter_deltas
from progress import is_cancelled
from projects import delete_derived_files

router = APIRouter()

_DEPS_DIR = Path("deps")

# Size-tiered scaling. Tiny repos get a small sample (cheap, fast); huge repos
# (10k+ files) get many more chunks, deeper bucketing, and more agent iterations
# so the diagram actually reflects their structure instead of an 8-node sketch.
#
# Columns:
#   max_files          tier upper bound (exclusive of next tier)
#   sample_cap         total chunks fed to the legacy one-shot LLM
#   bucket_cap         chunks per directory bucket
#   deep_bucket_thresh top-level dirs with > N files are sub-bucketed by 2-level path
#   file_list_cap      files included in the prompt's REPO FILE LIST
#   target_components  guidance string for the LLM's component count
#   flow_iterations    max agent tool-call iterations for the Flow generator
#   flow_node_target   guidance string for the Flow generator's Mermaid node count
#   chroma_fetch_limit how many chunks to pull from Chroma before bucketing
_SIZE_TIERS: tuple[tuple, ...] = (
    # tier,    max_files, sample, bucket, deep,  file_list, target,    iter, nodes,    chroma, overview
    ("tiny",     50,        30,    4,     10**9, 100,       "6-12",     4,   "6-10",    2000,   "3-6"),
    ("small",    300,       60,    5,     30,    220,       "10-18",    4,   "8-14",    2000,   "4-8"),
    ("medium",   2000,      110,   6,     50,    400,       "16-26",    5,   "10-18",   4000,   "5-10"),
    ("large",    8000,      170,   8,     80,    700,       "22-36",    6,   "14-24",   8000,   "6-12"),
    ("huge",     10**9,     230,   10,    120,   1000,      "28-48",    7,   "18-30",   16000,  "8-14"),
)


@dataclass
class _SizeProfile:
    tier: str
    file_count: int
    top_dir_count: int
    sample_cap: int
    bucket_cap: int
    deep_bucket_thresh: int
    file_list_cap: int
    target_components: str
    flow_iterations: int
    flow_node_target: str
    chroma_fetch_limit: int
    overview_target: str

    def size_signal(self) -> str:
        return (
            f"REPO SIZE SIGNAL: {self.file_count} indexed files across "
            f"{self.top_dir_count} top-level packages (size tier: {self.tier}). "
            f"Target {self.target_components} components — anything fewer would "
            f"under-represent a repo this size."
        )


def _size_profile_from_files(all_files: list[str]) -> _SizeProfile:
    file_count = len(all_files)
    top_dirs: set[str] = set()
    for f in all_files:
        top_dirs.add(f.split("/", 1)[0] if "/" in f else f)
    for tier, max_files, sc, bc, dt, flc, tc, fi, fn, cl, ov in _SIZE_TIERS:
        if file_count <= max_files:
            return _SizeProfile(
                tier=tier,
                file_count=file_count,
                top_dir_count=len(top_dirs),
                sample_cap=sc,
                bucket_cap=bc,
                deep_bucket_thresh=dt,
                file_list_cap=flc,
                target_components=tc,
                flow_iterations=fi,
                flow_node_target=fn,
                chroma_fetch_limit=cl,
                overview_target=ov,
            )
    raise RuntimeError("size tier table is missing a catch-all bucket")


def _size_profile_for_repo(repo_id: str) -> _SizeProfile:
    """Load the cached file list and compute a size profile.

    Falls back to the smallest tier if no file list is cached — better to
    under-sample than to crash on a fresh/incomplete index.
    """
    files_path = _DEPS_DIR / f"{repo_id}_files.json"
    if not files_path.exists():
        return _size_profile_from_files([])
    try:
        with open(files_path, "r", encoding="utf-8") as f:
            return _size_profile_from_files(json.load(f) or [])
    except (OSError, json.JSONDecodeError):
        return _size_profile_from_files([])

_ZOOM_FILE_CHUNK_CAP = 4  # per-file chunk cap for zoom context
_ZOOM_FILES_CAP = 6       # how many files from a component we pull chunks from
_zoom_cache: dict[tuple, dict] = {}  # in-memory cache: (repo_id, component_id, q_hash) -> response
_trace_cache: dict[tuple, dict] = {}  # in-memory cache: (repo_id, origin_file, question_hash) -> response

# Background job tracker for system_flow generation. Single-process uvicorn,
# so an in-memory dict + lock is sufficient. Each entry: {status, error}
# where status ∈ {"running", "done", "error"}.
_FLOW_JOBS: dict[str, dict] = {}
_FLOW_JOBS_LOCK = threading.Lock()

# Hierarchical generator: one top-level overview + N parallel subsystem detail
# jobs. The overview lives at the usual cache path; each subsystem detail lives
# at deps/{repo_id}_subsystems/{subsystem_id}.json.
#
# Used for every repo, not just large/huge — the drill-down UX is the
# product's primary affordance for understanding architecture, regardless of
# repo size. Tiny repos still get an overview; the per-tier overview_target
# range in _SIZE_TIERS keeps tiny repos from being over-decomposed.
#
# _SUBSYSTEM_JOBS shape: {repo_id: {subsystem_id: {"status": ..., "error": ...}}}
_SUBSYSTEM_FANOUT_CONCURRENCY = 4
_SUBSYSTEM_SAMPLE_CAP = 80
_SUBSYSTEM_BUCKET_CAP = 6
_SUBSYSTEM_TARGET_RANGE = "5-15"
_SUBSYSTEM_JOBS: dict[str, dict[str, dict]] = {}
_SUBSYSTEM_JOBS_LOCK = threading.Lock()

# Live progress events for the System / Flow overview generation pipeline.
# Frontend overlays poll GET /system_flow/{repo_id}/events?since=<seq> while
# the diagram is being built so the user sees a running narration ("Reading
# README", "Designing subsystems", "subsystem X ready") instead of a static
# "Loading…" spinner. Events are append-only with a monotonic seq per repo,
# capped to the last _FLOW_EVENTS_MAX entries.
_FLOW_EVENTS: dict[str, list[dict]] = {}
_FLOW_EVENTS_NEXT: dict[str, int] = {}
_FLOW_EVENTS_LOCK = threading.Lock()
_FLOW_EVENTS_MAX = 200


def _push_flow_event(repo_id: str, kind: str, message: str = "", **payload) -> None:
    """Append one progress event for `repo_id`.

    `kind` is the machine-readable category (e.g. 'overview.start',
    'subsystem.done'); `message` is the human-readable line shown in the
    overlay; extra fields (subsystem_id, count, etc.) ride along in payload.
    """
    with _FLOW_EVENTS_LOCK:
        seq = _FLOW_EVENTS_NEXT.get(repo_id, 1)
        ev = {"seq": seq, "kind": kind, "message": message}
        if payload:
            ev.update(payload)
        events = _FLOW_EVENTS.setdefault(repo_id, [])
        events.append(ev)
        if len(events) > _FLOW_EVENTS_MAX:
            del events[: len(events) - _FLOW_EVENTS_MAX]
        _FLOW_EVENTS_NEXT[repo_id] = seq + 1


def _clear_flow_events(repo_id: str) -> None:
    with _FLOW_EVENTS_LOCK:
        _FLOW_EVENTS.pop(repo_id, None)
        _FLOW_EVENTS_NEXT.pop(repo_id, None)


def _get_flow_events_since(repo_id: str, since: int) -> tuple[list[dict], int]:
    with _FLOW_EVENTS_LOCK:
        events = _FLOW_EVENTS.get(repo_id) or []
        out = [e for e in events if e["seq"] > since]
        next_seq = _FLOW_EVENTS_NEXT.get(repo_id, 1)
        return out, next_seq


def _subsystem_dir(repo_id: str) -> Path:
    return _DEPS_DIR / f"{repo_id}_subsystems"


def _subsystem_path(repo_id: str, subsystem_id: str) -> Path:
    # Subsystem ids come from model output, so never let one act as a path.
    name = re.sub(r"[^A-Za-z0-9_-]", "_", subsystem_id)
    if name != subsystem_id:
        name += "_" + hashlib.md5(subsystem_id.encode()).hexdigest()[:8]
    return _subsystem_dir(repo_id) / f"{name}.json"


def _set_subsystem_job(repo_id: str, subsystem_id: str, **kwargs) -> None:
    with _SUBSYSTEM_JOBS_LOCK:
        repo_jobs = _SUBSYSTEM_JOBS.setdefault(repo_id, {})
        cur = repo_jobs.setdefault(subsystem_id, {})
        cur.update(kwargs)


def _get_subsystem_job(repo_id: str, subsystem_id: str) -> dict | None:
    with _SUBSYSTEM_JOBS_LOCK:
        repo_jobs = _SUBSYSTEM_JOBS.get(repo_id) or {}
        job = repo_jobs.get(subsystem_id)
        return dict(job) if job else None


def _clear_subsystem_jobs(repo_id: str) -> None:
    with _SUBSYSTEM_JOBS_LOCK:
        _SUBSYSTEM_JOBS.pop(repo_id, None)


def _set_flow_job(repo_id: str, **kwargs) -> None:
    with _FLOW_JOBS_LOCK:
        cur = _FLOW_JOBS.get(repo_id, {})
        cur.update(kwargs)
        _FLOW_JOBS[repo_id] = cur


def _get_flow_job(repo_id: str) -> dict | None:
    with _FLOW_JOBS_LOCK:
        job = _FLOW_JOBS.get(repo_id)
        return dict(job) if job else None


def _flow_job_running(repo_id: str) -> bool:
    job = _get_flow_job(repo_id)
    return bool(job and job.get("status") == "running")


def _run_flow_generation(repo_id: str, backup_text: str | None = None) -> None:
    """Background runner for _generate_system_flow_doc.

    Records job status on completion / failure, and restores the previous
    cache file from `backup_text` if regeneration fails (so a failed POST
    /regenerate does not leave the user without a usable diagram).
    """
    cache_path = _DEPS_DIR / f"{repo_id}_system_flow.json"

    def _restore_backup() -> None:
        if backup_text is None:
            return
        try:
            _DEPS_DIR.mkdir(exist_ok=True)
            cache_path.write_text(backup_text, encoding="utf-8")
        except OSError:
            pass

    try:
        _generate_system_flow_doc(repo_id)
        _set_flow_job(repo_id, status="done", error=None)
    except HTTPException as e:
        _restore_backup()
        detail = e.detail if isinstance(e.detail, (str, dict)) else str(e.detail)
        _set_flow_job(repo_id, status="error", error=detail)
    except Exception as e:
        _restore_backup()
        _set_flow_job(repo_id, status="error", error=str(e))


# Files that disclose the repo's tech stack outright. Always included so
# Nemotron can name actual frameworks/libraries/models instead of guessing.
_MANIFEST_FILE_NAMES = {
    "requirements.txt", "pyproject.toml", "setup.py", "setup.cfg", "Pipfile",
    "Pipfile.lock", "poetry.lock", "environment.yml", "conda.yml",
    "package.json", "package-lock.json", "yarn.lock", "pnpm-lock.yaml",
    "Cargo.toml", "Cargo.lock", "go.mod", "go.sum", "build.gradle",
    "pom.xml", "build.sbt", "Gemfile", "Gemfile.lock", "composer.json",
    "Dockerfile", "docker-compose.yml", "docker-compose.yaml",
    "Procfile", "Makefile",
}


# ── System diagram ───────────────────────────────────────────────────────────


def _sample_chunks_for_system(
    repo_id: str,
    profile: _SizeProfile | None = None,
) -> list[dict]:
    """Sample chunks that cover the repo's structure plus tech-stack manifests.

    Strategy:
      1. Always include every chunk we have for manifest files (requirements.txt,
         package.json, Dockerfile, etc.) — strongest signal for specific
         frameworks/models/libraries the LLM should name.
      2. Bucket every other chunk by directory and pull up to `bucket_cap`
         (code-first) from each. For top-level dirs that contain more than
         `deep_bucket_thresh` files, we sub-bucket by 2-level path so a single
         mega-directory like `src/` doesn't collapse to `bucket_cap` chunks
         total — each second-level child gets its own bucket.

    Total bounded by `profile.sample_cap`. When `profile` is None we read the
    cached file list to derive one (so callers like onboarding.py don't need
    to plumb it through).
    """
    if profile is None:
        profile = _size_profile_for_repo(repo_id)

    collection = get_collection(repo_id)
    results = collection.get(
        limit=profile.chroma_fetch_limit,
        include=["documents", "metadatas"],
    )
    docs = results.get("documents") or []
    metas = results.get("metadatas") or []

    out: list[dict] = []
    seen_keys: set[tuple] = set()

    def _push(doc: str, meta: dict) -> bool:
        key = (meta.get("file_path", ""), meta.get("start_line", 0))
        if key in seen_keys:
            return False
        seen_keys.add(key)
        out.append({"text": doc, "metadata": meta})
        return len(out) >= profile.sample_cap

    # 1. Manifests first — always.
    for doc, meta in zip(docs, metas):
        fp = meta.get("file_path", "")
        name = fp.rsplit("/", 1)[-1]
        if name in _MANIFEST_FILE_NAMES:
            if _push(doc, meta):
                return out

    # 2. Compute per-top-level-dir file diversity so we know which top dirs
    # warrant deep (2-level) bucketing.
    top_dir_files: dict[str, set[str]] = {}
    for meta in metas:
        fp = meta.get("file_path", "") or ""
        top = fp.split("/", 1)[0] if "/" in fp else fp
        top_dir_files.setdefault(top, set()).add(fp)

    deep_top_dirs = {
        top for top, files in top_dir_files.items()
        if len(files) > profile.deep_bucket_thresh
    }

    def _bucket_key(fp: str) -> str:
        parts = fp.split("/")
        if len(parts) <= 1:
            return parts[0]
        if parts[0] in deep_top_dirs and len(parts) >= 2:
            return f"{parts[0]}/{parts[1]}"
        return parts[0]

    by_bucket: dict[str, list[tuple[str, dict]]] = {}
    for doc, meta in zip(docs, metas):
        fp = meta.get("file_path", "") or ""
        by_bucket.setdefault(_bucket_key(fp), []).append((doc, meta))

    def _is_code(meta: dict) -> bool:
        ct = meta.get("content_type")
        if ct == "code":
            return True
        lang = (meta.get("language") or "").lower()
        return lang not in ("text", "markdown", "md", "")

    # Sort buckets so the largest buckets get visited first — they tend to
    # carry the most architectural signal — but every bucket gets at least
    # one shot before any bucket gets a second.
    bucket_order = sorted(by_bucket.items(), key=lambda kv: -len(kv[1]))
    for _, items in bucket_order:
        items.sort(key=lambda dm: (0 if _is_code(dm[1]) else 1))

    # Round-robin across buckets up to bucket_cap rounds, so coverage stays
    # broad even when sample_cap < sum(bucket_cap per bucket).
    for round_idx in range(profile.bucket_cap):
        for _, items in bucket_order:
            if round_idx >= len(items):
                continue
            doc, meta = items[round_idx]
            if _push(doc, meta):
                return out

    return out


def _build_system_prompt(
    files: list[str],
    chunks: list[dict],
    profile: _SizeProfile,
) -> str:
    chunks_block = ""
    for chunk in chunks:
        meta = chunk["metadata"]
        chunks_block += f"[{meta.get('file_path', '')}:{meta.get('start_line', 1)}]\n"
        chunks_block += f"```{meta.get('language','')}\n{chunk['text']}\n```\n\n"

    files_block = "\n".join(files[:profile.file_list_cap])
    size_signal = profile.size_signal()

    return f"""You are a senior software architect producing a SYSTEM ARCHITECTURE
DIAGRAM of the repository below. The output must read like a textbook
architecture diagram: it identifies the architectural style/pattern, places
each component in the correct architectural tier, and uses standard
system-design vocabulary throughout (client, gateway, ingress, controller,
service, worker, broker, message queue, cache, store, pub/sub, sync vs async,
fan-out, retrieval, pipeline, etc.). Every node must name the SPECIFIC
frameworks, models, libraries, services, and core functionalities that make up
that component, grounded in the manifests and code samples provided. Vague
labels like "Backend" or "Database" are unacceptable.

CRITICAL: Everywhere below, phrases like "e.g." / "for example" / sample edge
wording are ILLUSTRATION ONLY — they describe the SHAPE of good answers, not
this repository. Name ONLY technologies, routes, and services that appear in
the REPO FILE LIST or REPRESENTATIVE CODE SAMPLES. Never copy example stack
names from these instructions into your JSON unless the repo's own files justify
them.

Then list directed edges between components with concrete protocol-aware
labels (e.g. "POST /resource → JSON body", "database client query with filter",
"subprocess shell invocation") rather than
generic phrases like "HTTP requests" or "data". Each edge declares whether
the call is synchronous (request/response, blocking) or asynchronous
(fire-and-forget, queued, streamed, eventual).

Respond with ONLY a single JSON object — no prose, no code fences:

{{
  "architecture": {{
    "pattern": "<one canonical pattern name that matches THIS repo's observed code — could be anything from 'Layered Web Service' to 'Plugin-Based CLI' to 'Game Engine with ECS' to 'Static Site Generator' to 'Retrieval-Augmented Generation Pipeline' — pick what genuinely fits, do not default to whichever appeared first in this list>",
    "style": "<short architectural style, e.g. 'Layered + Service-Oriented', 'Client/Server', 'Microservices', 'Monolith', 'Pipes-and-Filters'>",
    "summary": "<1-2 sentences: how data and control flow through the system at a high level. Use standard architectural vocabulary.>",
    "layers": ["<ordered list of architectural tiers actually present in the system, drawn from: 'client', 'presentation', 'api_gateway', 'application', 'domain', 'integration', 'data', 'infrastructure'>"]
  }},
  "components": [
    {{
      "id": "<short_snake_case_id>",
      "label": "<specific human label using THIS repo's real stack, e.g. '<framework> HTTP service' or '<database> persistence layer'>",
      "kind": "ui" | "service" | "database" | "external" | "queue" | "worker" | "cache",
      "tier": "client" | "presentation" | "api_gateway" | "application" | "domain" | "integration" | "data" | "infrastructure",
      "description": "<2-3 sentences explaining what THIS component specifically does in THIS codebase. Name concrete endpoints, classes, models, or pipelines. NO filler.>",
      "tech": ["<specific lib/framework/model/service>", ...],
      "responsibilities": ["<short verb-led bullet>", "<short verb-led bullet>", ...],
      "files": ["<relative file path>", ...]
    }}
  ],
  "edges": [
    {{
      "id": "<short_edge_id>",
      "from": "<component id>",
      "to": "<component id>",
      "label": "<short interaction label with real call shape from code, e.g. 'POST /path (HTTP/JSON)' or 'DB query with filter'>",
      "protocol": "<one short tag, e.g. 'HTTP/JSON', 'gRPC', 'SDK', 'subprocess', 'fs', 'websocket', 'REST', 'pub/sub', 'AMQP'>",
      "sync": "sync" | "async",
      "data": "<one short phrase describing the payload, e.g. 'JSON request body' or 'binary/stream payload'>"
    }}
  ]
}}

Tier rules (place each component in the most accurate tier):
- client          — browsers, CLIs, mobile apps, anything outside the deployable.
- presentation    — server-rendered UI, SPA shells, static page templates.
- api_gateway     — ingress / routing / reverse-proxy / API edge.
- application     — controllers, request handlers, FastAPI/Express routers, orchestration.
- domain          — core business/algorithmic logic (retrieval, ranking, parsing, agents).
- integration     — clients to external services, SDKs, adapters, message brokers.
- data            — databases, vector stores, file/object stores, caches.
- infrastructure  — schedulers, workers, queues, runtime/platform services.

Sync vs async rules:
- "sync"  — caller blocks for a response (HTTP request/response, function call, SDK call).
- "async" — caller does not wait (publish to queue, fire-and-forget event, background task,
            streaming where the connection is held open for an open-ended event stream
            should still be "sync" if it's a single request awaiting tokens; use "async"
            when control returns to the caller before completion).

{size_signal}

Decomposition rule — break the system out aggressively, don't lump it together:
- Use the REPO SIZE SIGNAL above to anchor your component count. The target
  range ({profile.target_components}) is grounded in this repo's actual file count
  and top-level package count — landing meaningfully below it means you have
  collapsed real subsystems into generic boxes. Err strongly on the side
  of MORE, never fewer — the diagram's job is to REVEAL the system, not
  abstract it away. If in doubt, SPLIT.
- A "service container" is the biggest decomposition trap. If a single backend
  process has multiple ROUTERS, PIPELINES, or sub-modules (e.g. separate HTTP
  routers, CLI entrypoints, or job runners), each MUST appear as its own
  application-tier node. Likewise for distinct domain logic blocks (parser,
  validators, orchestration, background workers) — each gets its own node.
- Every distinct model, tool, library, runtime, daemon, or external service
  that plays a real role in the data/control flow MUST be its OWN component
  — not a chip buried inside another component. Each is independently
  swappable, monitorable, or upgradable, so each gets a node. Examples that
  should each be standalone components when present:
    • each LLM or chat-completion provider named in config or code (two distinct
      model IDs ⇒ two nodes)
    • each embedding / encoder model if present
    • each reranker or re-ranking stage if present
    • each vector store, primary database, cache, or object store if present
    • code parsers or AST tooling if present (only when justified by imports)
    • subprocess, worker, or filesystem automation if it is part of runtime flow
    • each major router or sub-service of the API server, when distinct
      (split by route prefix, package, or mount — use the repo's real paths)
    • ONE browser/app UI node if there is a real interactive client — describe
      API calls, streaming, and rendering in that node only.
    • Do NOT add standalone components whose job is STATIC ASSET DELIVERY ONLY
      (serving CSS/JS/images/fonts/HTML as files, CDN, StaticFiles mounts,
      compressed public folders, nginx static blocks, WhiteNoise-only layer).
      No edges for «browser loads stylesheet» or «serves favicon.ico» — those are
      not part of application data/control flow for this diagram.
    • Frontend sub-widgets that materially affect HOW data is fetched or shown
      (syntax highlighters, editors, streaming client handlers) MAY be
      separate nodes only when they imply distinct runtime/API behavior; not when
      they are purely presentational wrappers around static files.
    • each background task system, scheduler, queue, or cache
    • each notable storage backend (postgres, redis, sqlite, S3, etc.)
- A "service" container (FastAPI, Express, etc.) is allowed as ONE node, but
  its responsibilities should describe orchestration only — every heavy
  ML/IO/storage tool it CALLS must appear as a separate node connected by an
  edge. The diagram should read like a runtime data-flow graph, not an org
  chart.
- Use kind=external for hosted/3rd-party services AND for locally-run ML
  models that are conceptually pluggable (name the exact model/provider from
  the repo when known).
- No edge cap. Every meaningful runtime call between two components should
  appear as an edge. If a component has no edges, drop it (it isn't real).
- Connectivity rule: the final graph MUST be weakly connected (all components
  belong to one connected graph). If a component has no obvious direct call,
  add a plausible orchestration/context edge anyway (creative but defensible),
  so users can traverse from any node to any other node.

Other hard rules:
- All edge from/to MUST reference a component id.
- id values are unique, lowercase, snake_case.
- `label` MUST mention the actual technology where it can be inferred. Use
  the manifest files and import statements to extract concrete names. Examples
  of GOOD labels (generic shapes — substitute what THIS repo actually uses):
  "HTTP service (framework + ASGI server from requirements)", "Primary SQL store
  (driver from imports)", "Hosted LLM (model id string from env/config)",
  "Browser UI (calls REST per static/app code)". BAD: "Backend", "Database",
  "LLM", generic "Frontend", "ML pipeline", "Static asset server",
  "CSS/JS delivery".
- Prefer label format: "<component name> (<what it does>)". The parenthetical
  should be a short action phrase (3-8 words), e.g. "Query Reranker (reranks
  top-12 candidates)" or "Code Splitter (chunks AST/code blocks)".
- `tech` MUST list 2–6 concrete entries. Pull names from imports, package
  manifests, and code patterns only — do not paste technologies from these
  instructions. If a model is referenced by string in the code, include the
  EXACT string.
- `responsibilities` MUST list 2–4 short verb-led bullets describing what the
  component DOES in this codebase, using behaviors visible in the samples.
- `description` MUST reference at least one concrete artifact (endpoint,
  function, class, model name) when one is visible in the code samples.
- Include external services (LLM APIs, embedding APIs, auth providers,
  third-party SaaS) as kind "external" with the specific provider+model.
- 1–3 source-of-truth files per component in its `files` array — only paths
  that appear in the REPO FILE LIST.
- Edge `label` should describe the SHAPE of the call, not just its existence.
  Prefer protocol-aware phrasing.
- Do NOT invent technologies. Only name tech you can justify from the
  manifests, imports, or code patterns you see.

REPO FILE LIST (first 200):
{files_block}

REPRESENTATIVE CODE SAMPLES (manifests first, then per-directory code):
{chunks_block}

JSON:"""


_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*\n?", re.IGNORECASE)


def _scan_balanced_object(text: str, start: int) -> str | None:
    """Walk the string from `start` (which must be a `{`) tracking depth,
    respecting JSON string escapes, and return the substring up to the
    matching `}`. Returns None if no balanced object found."""
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def _repair_truncated_json(text: str, start: int) -> str | None:
    """Best-effort repair when the model truncated mid-object: close any open
    quote, drop trailing partial token, then add the right number of `}`/`]`
    closers. Tries strict json.loads on the repaired string and returns the
    original (with closers) on success."""
    in_str = False
    esc = False
    stack: list[str] = []
    last_safe = -1  # index of last position where we could safely truncate
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
                last_safe = i
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if stack and ((ch == "}" and stack[-1] == "{") or (ch == "]" and stack[-1] == "[")):
                stack.pop()
                last_safe = i
            else:
                # Unbalanced — bail out, repair won't be clean.
                return None
        elif ch in ",}]" or not ch.isspace():
            if not in_str and ch in ",":
                last_safe = i

    if last_safe < start:
        return None

    chunk = text[start:last_safe + 1].rstrip().rstrip(",")
    closers = "".join("}" if c == "{" else "]" for c in reversed(stack))
    candidate = chunk + closers
    try:
        json.loads(candidate)
        return candidate
    except Exception:
        return None


def _parse_json_from_llm(text: str) -> dict | None:
    """Extract a JSON object from a model response. Tolerates code fences,
    reasoning preambles, and (best-effort) truncated tail output."""
    if not text:
        return None
    # Strip common decorations.
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _CODE_FENCE_RE.sub("", cleaned)
    cleaned = cleaned.replace("```", "").strip()
    if not cleaned:
        return None

    # 1) Whole string parse.
    try:
        return json.loads(cleaned)
    except Exception:
        pass

    # 2) Balanced-scan from the first '{' — robust to trailing prose.
    first = cleaned.find("{")
    if first == -1:
        return None
    block = _scan_balanced_object(cleaned, first)
    if block:
        try:
            return json.loads(block)
        except Exception:
            pass

    # 3) Greedy regex fallback.
    m = _JSON_BLOCK_RE.search(cleaned)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass

    # 4) Repair truncated output by closing open brackets.
    repaired = _repair_truncated_json(cleaned, first)
    if repaired:
        try:
            return json.loads(repaired)
        except Exception:
            return None
    return None


def _component_is_static_asset_only(comp: dict) -> bool:
    """True when the node's text clearly describes static file/CDN/asset serving only.

    Used to strip diagram clutter the user explicitly does not want. Conservative:
    avoids dropping a normal SPA UI unless it only talks about delivering assets.
    """
    label = str(comp.get("label") or "").lower()
    description = str(comp.get("description") or "").lower()
    tech_s = " ".join(str(t) for t in (comp.get("tech") or []) if isinstance(t, str)).lower()
    resp_s = " ".join(str(r) for r in (comp.get("responsibilities") or []) if isinstance(r, str)).lower()
    blob = " ".join([label, description, tech_s, resp_s])

    phrases = (
        "static file", "static files", "static asset", "static assets",
        "staticfiles", "static mount", "mount static", "serve static",
        "serving static", "compressed static", "asset delivery",
        "cdn ", "cdn.", " whitenoise", "white noise",
        "gzip static", ".mime", "mimetype", "mime type",
        "delivery of css", "delivery of js", "css bundle", "js bundle",
        "bundled asset", "public folder", "public directory",
        "nginx static", "spa shell", "static hosting",
        " stylesheet", "favicon", "font file",
    )
    if any(p in blob for p in phrases):
        return True

    # Starlette/FastAPI static mounts, WhiteNoise, etc.
    if "staticfiles" in tech_s or "whitenoise" in tech_s:
        return True

    return False


def _edge_is_static_delivery_only(edge: dict) -> bool:
    blob = " ".join([
        str(edge.get("label") or ""),
        str(edge.get("protocol") or ""),
        str(edge.get("data") or ""),
    ]).lower()
    needles = (
        "static asset", "static file",
        ".css\"", ".jpg\"", ".jpeg\"", ".svg\"", ".svg ", ".png\"", ".webp\"",
        ".ico\"", ".woff", ".woff2", "cache-control",
        "stylesheet", "mime type",
        "/static/", "favicon",
    )
    return any(n in blob for n in needles)


def _normalize_parsed_doc(parsed: dict, repo_id: str) -> dict:
    """Validate + clean the LLM-emitted {architecture, components, edges} sidecar.

    Same post-processing the legacy one-shot generator did: kind→tier mapping,
    static-asset filtering, edge sync inference, weakly-connected bridging,
    layer ordering. Pulled out so the new agentic generator can reuse it.
    """
    def _str_list(v) -> list[str]:
        if not isinstance(v, list):
            return []
        out: list[str] = []
        for x in v:
            if isinstance(x, str):
                s = x.strip()
                if s:
                    out.append(s)
        return out

    valid_tiers = {
        "client", "presentation", "api_gateway", "application",
        "domain", "integration", "data", "infrastructure",
    }
    kind_to_tier = {
        "ui": "presentation",
        "service": "application",
        "worker": "infrastructure",
        "queue": "infrastructure",
        "cache": "data",
        "database": "data",
        "external": "integration",
    }

    cleaned_components: list[dict] = []
    for c in parsed["components"]:
        if not isinstance(c, dict):
            continue
        cid = c.get("id")
        if not isinstance(cid, str) or not cid.strip():
            continue
        tech = _str_list(c.get("tech"))
        responsibilities = _str_list(c.get("responsibilities"))
        description = str(c.get("description") or "").strip()
        base_label = str(c.get("label") or cid).strip()
        kind = str(c.get("kind") or "service").strip()
        tier = str(c.get("tier") or "").strip().lower()
        if tier not in valid_tiers:
            tier = kind_to_tier.get(kind, "application")
        # Prefer titles like "Component (what it does)" for scanability in dense
        # diagrams. If model omitted this pattern, synthesize a concise suffix.
        if "(" not in base_label and ")" not in base_label:
            action = ""
            if responsibilities:
                action = responsibilities[0]
            elif description:
                action = description.split(".")[0].strip()
            if action:
                action = re.sub(r"\s+", " ", action).strip(" .,:;")
                if len(action) > 56:
                    action = action[:56].rstrip() + "…"
                base_label = f"{base_label} ({action})"
        cleaned_components.append({
            "id": cid.strip(),
            "label": base_label,
            "kind": kind,
            "tier": tier,
            "description": description,
            "tech": tech,
            "responsibilities": responsibilities,
            "files": _str_list(c.get("files"))[:6],
        })

    comp_ids = {c["id"] for c in cleaned_components}

    cleaned_edges: list[dict] = []
    for e in parsed["edges"]:
        if not isinstance(e, dict):
            continue
        a, b = e.get("from"), e.get("to")
        if a not in comp_ids or b not in comp_ids:
            continue
        sync_raw = str(e.get("sync") or "").strip().lower()
        if sync_raw not in ("sync", "async"):
            # Heuristic fallback from protocol/label text.
            blob = " ".join([
                str(e.get("protocol") or ""),
                str(e.get("label") or ""),
                str(e.get("data") or ""),
            ]).lower()
            sync_raw = "async" if any(t in blob for t in (
                "queue", "pub/sub", "pubsub", "publish", "amqp", "kafka",
                "broker", "event", "background", "fire-and-forget",
            )) else "sync"
        cleaned_edges.append({
            "id": str(e.get("id") or f"{a}_to_{b}").strip(),
            "from": a,
            "to": b,
            "label": str(e.get("label") or "").strip(),
            "protocol": str(e.get("protocol") or "").strip(),
            "sync": sync_raw,
            "data": str(e.get("data") or "").strip(),
        })

    # Omit static-file/CDN-style nodes and static-delivery-only edges — focus on runtime flow.
    static_ids = {
        c["id"] for c in cleaned_components
        if _component_is_static_asset_only(c)
    }
    if static_ids:
        cleaned_components = [c for c in cleaned_components if c["id"] not in static_ids]
    comp_ids = {c["id"] for c in cleaned_components}
    cleaned_edges = [
        e for e in cleaned_edges
        if e["from"] in comp_ids and e["to"] in comp_ids
        and not _edge_is_static_delivery_only(e)
    ]

    # Keep the graph connected so the UI always shows one coherent system map.
    if len(cleaned_components) > 1:
        by_id = {c["id"]: c for c in cleaned_components}
        adjacency: dict[str, set[str]] = {cid: set() for cid in by_id}
        for e in cleaned_edges:
            a, b = e["from"], e["to"]
            if a in adjacency and b in adjacency:
                adjacency[a].add(b)
                adjacency[b].add(a)

        def _component(start: str, remaining: set[str]) -> set[str]:
            stack = [start]
            seen = {start}
            while stack:
                cur = stack.pop()
                for nxt in adjacency.get(cur, set()):
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            return seen & remaining

        unvisited = set(by_id)
        groups: list[set[str]] = []
        while unvisited:
            seed = next(iter(unvisited))
            grp = _component(seed, unvisited)
            groups.append(grp)
            unvisited -= grp

        if len(groups) > 1:
            services = [c["id"] for c in cleaned_components if c.get("kind") == "service"]
            anchor = services[0] if services else cleaned_components[0]["id"]
            existing_ids = {e["id"] for e in cleaned_edges}

            def _new_edge_id(base: str) -> str:
                cand = base
                i = 2
                while cand in existing_ids:
                    cand = f"{base}_{i}"
                    i += 1
                existing_ids.add(cand)
                return cand

            anchor_group = next((g for g in groups if anchor in g), groups[0])
            for grp in groups:
                if grp is anchor_group:
                    continue
                target = next(iter(grp))
                cleaned_edges.append({
                    "id": _new_edge_id(f"bridge_{anchor}_to_{target}"),
                    "from": anchor,
                    "to": target,
                    "label": "orchestrates shared runtime context",
                    "protocol": "logical",
                    "data": "control/context coupling",
                })

    arch_in = parsed.get("architecture") if isinstance(parsed.get("architecture"), dict) else {}
    valid_layers = {
        "client", "presentation", "api_gateway", "application",
        "domain", "integration", "data", "infrastructure",
    }
    layers_in = arch_in.get("layers") if isinstance(arch_in.get("layers"), list) else []
    cleaned_layers: list[str] = []
    for ly in layers_in:
        if isinstance(ly, str) and ly.strip().lower() in valid_layers and ly.strip().lower() not in cleaned_layers:
            cleaned_layers.append(ly.strip().lower())
    if not cleaned_layers:
        # Synthesize from the tiers actually used by components.
        present = {c["tier"] for c in cleaned_components if c.get("tier")}
        order = ["client", "presentation", "api_gateway", "application",
                 "domain", "integration", "data", "infrastructure"]
        cleaned_layers = [t for t in order if t in present]

    architecture = {
        "pattern": str(arch_in.get("pattern") or "").strip(),
        "style": str(arch_in.get("style") or "").strip(),
        "summary": str(arch_in.get("summary") or "").strip(),
        "layers": cleaned_layers,
    }

    return {
        "repo_id": repo_id,
        "architecture": architecture,
        "components": cleaned_components,
        "edges": cleaned_edges,
    }


# ── Agentic system-diagram generator ─────────────────────────────────────────
#
# Replaces the old one-shot prompt over sampled chunks. The model uses the
# same tool primitives as the /agent endpoint (directory_tree, read_file,
# grep, list_files, find_references, semantic_search) to investigate the
# repo, then emits a Mermaid flowchart + a components/edges JSON sidecar.

# NOTE: max iterations is now per-profile (see _SizeProfile.flow_iterations);
# the constant is gone on purpose — large repos get more iterations than small ones.
_AGENT_DIAGRAM_OBSERVATION_BUDGET = 1800
_AGENT_DIAGRAM_BOOTSTRAP_BUDGET = 2400


def _stream_until_terminator(llm, prompt: str) -> str:
    """Stream tokens, stopping early on </tool_calls>, </tool_call>, or </answer>.

    Without early termination the model generates up to max_tokens (8192) before
    returning, which makes each iteration take 60–120s. With it, tool-call
    iterations finish in ~5–15s once the closing tag is emitted, and final
    answers stop right after `</answer>`.
    """
    accumulated = ""
    try:
        for delta in iter_deltas(llm.stream_complete(prompt)):
            accumulated += delta
            if "</answer>" in accumulated:
                return accumulated
            if "</tool_calls>" in accumulated:
                return accumulated
            if "</tool_call>" in accumulated and "<tool_calls>" not in accumulated:
                return accumulated
    except Exception:
        if accumulated:
            return accumulated
        raise
    return accumulated

_DIAGRAM_SYSTEM_PROMPT = """You are a senior software architect with read-only tools over an indexed
codebase. Your single job is to produce a Mermaid `graph TD` flowchart of THIS
INDEXED repository's runtime architecture, grounded in files you actually read.

CRITICAL — WHICH REPO TO DIAGRAM:
Diagram ONLY the repository whose files appear in tool observations. The host
chat product or any FastAPI/RAG/code-search app you may know from training data
is NOT what to diagram, even if the host happens to be one. If the README,
manifest, or source files describe a game engine, ML library, blog template,
CLI utility, etc. — diagram THAT. Names, frameworks, endpoints, and components
must come ONLY from observed file contents, not from your priors.

Available tools:
{tools}

Single tool — reply with ONLY this:
<tool_call name="tool_name">{{"arg": "value"}}</tool_call>

Multiple tools at once (preferred when reads are independent — server runs them in parallel):
<tool_calls>[
  {{"name": "read_file", "args": {{"path": "..."}}}},
  {{"name": "read_file", "args": {{"path": "..."}}}}
]</tool_calls>

Your job is finished only when you write a final <answer>...</answer>.

REQUIRED EXPLORATION before <answer>:
- The seed observations already include directory_tree + the README + a manifest + an entry point.
- After reviewing those, issue at least one more <tool_calls> batch to read_file the core modules the entry point imports. Follow the import graph; do not stop after only the entry point.
- Use grep / find_references to confirm a connection when an edge isn't obvious from one file.
- 2 to 4 iterations of tool calls is normal. Don't burn iterations re-reading files you already saw.

Final <answer> MUST contain EXACTLY two fenced blocks and nothing else outside the answer tags.

Block 1 — Mermaid flowchart. The shape below is a SYNTAX TEMPLATE only; the
node names, tech labels, and edge labels are placeholders — your real node ids
and labels MUST come from THIS repo's observed code:
```mermaid
graph TD
    %% nodes (replace ids/labels/tech with what you actually read)
    NODE_A["<Component A name><br/><i>&lt;tech from manifest&gt;</i>"]
    NODE_B["<Component B name><br/><i>&lt;tech from imports&gt;</i>"]
    %% edges (replace labels with the real call shape you observed)
    NODE_A -->|"<call shape>"| NODE_B
```

Block 2 — sidecar metadata. The keys are fixed; the VALUES below are
placeholders — replace with what THIS repo actually is. Pick the architectural
pattern that best matches the observed code (e.g. monolith, layered service,
event-driven, pub/sub, ETL pipeline, CLI tool, library, game loop, plugin
host, static site, MapReduce, microservice mesh — whatever fits). Do NOT
default to "Retrieval-Augmented Generation" or any other pattern unless the
observed files actually implement that pattern:
```json
{{
  "architecture": {{
    "pattern": "<the pattern this repo actually uses>",
    "style":   "<short architectural style>",
    "summary": "<1-2 sentences on data/control flow>",
    "layers":  ["<tier1>", "<tier2>", "<tier3>"]
  }},
  "components": [
    {{
      "id": "<short_snake_case>",
      "label": "<human label — same id is referenced by Mermaid nodes>",
      "kind": "ui|service|database|external|queue|worker|cache",
      "tier": "client|presentation|api_gateway|application|domain|integration|data|infrastructure",
      "description": "<2-3 sentences referencing concrete endpoints/classes/models you saw>",
      "tech": ["<specific lib/model/service>", ...],
      "responsibilities": ["<verb-led bullet>", ...],
      "files": ["<relative path 1>", "<relative path 2>"]
    }}
  ],
  "edges": [
    {{
      "id": "<short_edge_id>",
      "from": "<component id>",
      "to": "<component id>",
      "label": "<short call shape, e.g. POST /query (HTTP/JSON) or DB query>",
      "protocol": "HTTP/JSON|gRPC|SDK|subprocess|fs|websocket|pub/sub|...",
      "sync": "sync|async",
      "data": "<short payload phrase>"
    }}
  ]
}}
```

Mermaid rules (mirror the JSON sidecar — every Mermaid node must have a matching component id):
- Start with `graph TD` (top-down).
- Short snake_case node ids based on what THIS repo actually contains. Examples of GOOD ids depend on the repo: a web service might have `http_server`/`auth`/`db`; a game engine might have `renderer`/`physics`/`scene_graph`; a build tool might have `parser`/`emitter`/`fs`. Do NOT default to RAG-pipeline ids unless the repo is a RAG pipeline.
- Node labels: `id["Name<br/><i>tech</i>"]`. Use `<br/>`, not real newlines, inside the brackets. Avoid double quotes inside the label string — use single quotes if needed.
- Group by tier with `subgraph TierName ... end` when there are multiple tiers.
- Edge syntax — each edge MUST be exactly one of these two forms and nothing else:
    Sync:   `a -->|"label"| b`
    Async:  `a -.->|"label"| b`
  Do NOT write `<-->`, `<==>`, `<-.->`, doubled arrows, or chains like `a -->|"x"|<-->|"y"| b`. Each edge is a single arrow with one label between two nodes. Use TWO separate edges if data flows both ways.
- Edge labels MUST be wrapped in `|"..."|` with double quotes. Do not use raw `|label|` or unquoted text.
- {node_target} nodes total — use the REPO SIZE SIGNAL in the bootstrap user message to anchor that count. Collapse trivial helpers. Do NOT emit static-asset-only nodes (CSS/JS/font delivery).
- Every node id must appear as a `components[].id`. Every Mermaid edge must appear in `edges[]`.
- Keep the WHOLE answer (mermaid + json) under ~3500 tokens — the JSON sidecar gets cut off if you over-elaborate `description` or `responsibilities`. Keep them tight.

Hard rules:
- Name technologies, models, endpoints, and file paths ONLY from things you saw in tool observations. No inventions.
- 1 to 3 file paths per component in `files`, drawn from observed paths.
- `tech` lists 2–6 concrete entries inferred from imports/manifests.
- The graph must be weakly connected: every node reachable from any other (the server will bridge isolated pieces if needed, but try to make this true).
"""


def _agent_diagram_initial_calls(
    repo_id: str,
    all_files: list[str],
    profile: _SizeProfile | None = None,
) -> list[tuple[str, dict]]:
    """Force-bootstrap exploration: directory_tree, README, primary manifest, entry point.

    For medium+ repos, also list_files for the largest top-level packages so the
    agent starts with a real picture of the major subsystems instead of having
    to discover them via grep.
    """
    calls: list[tuple[str, dict]] = [("directory_tree", {})]
    if not all_files:
        return calls

    files_lc = [(f, f.lower()) for f in all_files]

    def _find(predicate) -> str | None:
        candidates = [f for f, fl in files_lc if predicate(fl)]
        if not candidates:
            return None
        candidates.sort(key=lambda p: (p.count("/"), len(p)))
        return candidates[0]

    readme = _find(lambda fl: fl.endswith("readme.md") or fl.endswith("readme.rst") or fl.endswith("/readme") or fl == "readme")
    if readme:
        calls.append(("read_file", {"path": readme}))

    manifest_priority = (
        "package.json", "pyproject.toml", "requirements.txt",
        "cargo.toml", "go.mod", "pom.xml", "gemfile", "dockerfile",
    )
    manifest = None
    for mp in manifest_priority:
        manifest = _find(lambda fl, mp=mp: fl == mp or fl.endswith("/" + mp))
        if manifest:
            break
    if manifest:
        calls.append(("read_file", {"path": manifest}))

    entry_candidates = (
        "app/main.py", "main.py", "app.py", "src/main.py",
        "src/index.ts", "src/index.js", "index.ts", "index.js",
        "server.py", "server.js", "src/app.py", "manage.py",
    )
    entry = None
    for ec in entry_candidates:
        if ec in all_files:
            entry = ec
            break
    if not entry:
        # Fallback: any *main* or *app* file shallow in the tree.
        entry = _find(lambda fl: fl.endswith("main.py") or fl.endswith("app.py") or fl.endswith("index.ts") or fl.endswith("index.js"))
    if entry:
        calls.append(("read_file", {"path": entry}))

    # For medium+ repos, seed the agent with directory listings of the largest
    # top-level packages. This gives the model a real starting picture of the
    # major subsystems instead of having to walk there via grep.
    if profile is not None and profile.tier in ("medium", "large", "huge"):
        top_dir_counts: dict[str, int] = {}
        for fp in all_files:
            top = fp.split("/", 1)[0] if "/" in fp else ""
            if not top:
                continue
            top_dir_counts[top] = top_dir_counts.get(top, 0) + 1
        # Skip dot/build/vendor dirs that rarely carry architectural signal.
        skip_prefixes = (".", "_")
        skip_exact = {"node_modules", "dist", "build", "target", "vendor",
                      "venv", "env", "tests", "test", "docs", "doc",
                      "examples", "example", "third_party", "deps"}
        ranked = sorted(
            (
                (top, n) for top, n in top_dir_counts.items()
                if not top.startswith(skip_prefixes) and top.lower() not in skip_exact
            ),
            key=lambda kv: -kv[1],
        )
        seed_count = {"medium": 3, "large": 5, "huge": 7}[profile.tier]
        for top, _ in ranked[:seed_count]:
            calls.append(("list_files", {"path": top}))

    return calls


_MERMAID_FENCE_RE = re.compile(r"```\s*mermaid\s+(.*?)```", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```\s*json\s+(.*?)```", re.DOTALL | re.IGNORECASE)
_MERMAID_DIRECTION_RE = re.compile(r"\bgraph\s+(TD|TB|LR|RL|BT)\b", re.IGNORECASE)


def _extract_mermaid_and_sidecar(answer_text: str) -> tuple[str | None, dict | None]:
    """Pull the ```mermaid``` block and the ```json``` sidecar out of a final answer."""
    if not answer_text:
        return None, None
    m = _MERMAID_FENCE_RE.search(answer_text)
    j = _JSON_FENCE_RE.search(answer_text)
    if not m:
        return None, None
    mermaid = m.group(1).strip()
    if not _MERMAID_DIRECTION_RE.search(mermaid):
        return None, None
    sidecar: dict | None = None
    if j:
        sidecar = _parse_json_from_llm(j.group(1))
    if not isinstance(sidecar, dict) or not isinstance(sidecar.get("components"), list):
        return mermaid, None
    if not isinstance(sidecar.get("edges"), list):
        sidecar["edges"] = []
    return mermaid, sidecar


def _format_observations(results: list[tuple[str, dict, str]], budget: int) -> tuple[str, str]:
    """Build the assistant's tool-call replay + the user's observation block."""
    compact_parts: list[str] = []
    obs_parts: list[str] = []
    for idx, (name, args, observation) in enumerate(results):
        compact_parts.append(f'<tool_call name="{name}">{json.dumps(args)}</tool_call>')
        obs = observation[:budget]
        if len(observation) > budget:
            obs += f"\n… [truncated, {len(observation)} chars total]"
        obs_parts.append(f"--- [{idx + 1}/{len(results)}] {name} ---\n<observation>\n{obs}\n</observation>")
    return "".join(compact_parts), "\n\n".join(obs_parts)


# ── Hierarchical (large/huge) generator ──────────────────────────────────────
#
# For repos in the large/huge size tiers, a single deep-dive LLM call would
# either skim or take 5+ minutes. Instead we split the work:
#   1. One fast LLM call produces a TOP-LEVEL OVERVIEW: 6-12 subsystem nodes
#      that each correspond to a coherent set of top-level dirs.
#   2. Per subsystem, a parallel mini-architecture call samples chunks scoped
#      to that subsystem's files and emits 5-15 internal components.
#   3. Fan-out runs in a background thread; the user gets the overview back
#      in ~30s and subsystem details fill in over the next ~60-90s.
#
# All disk caching uses deps/{repo_id}_system.json for the overview and
# deps/{repo_id}_subsystems/{subsystem_id}.json for each subsystem detail.


def _is_code_meta(meta: dict) -> bool:
    ct = meta.get("content_type")
    if ct == "code":
        return True
    lang = (meta.get("language") or "").lower()
    return lang not in ("text", "markdown", "md", "")


def _sample_for_overview(repo_id: str, profile: _SizeProfile) -> list[dict]:
    """Pull manifests + READMEs (any depth) — the highest-signal chunks for
    inferring what the top-level subsystems of a repo are.

    Both the Chroma fetch and output caps scale with `profile`: a 17k-file
    repo can easily have hundreds of nested READMEs, and the previous
    hardcoded 4000-fetch / 60-output caps starved the LLM of grounding,
    which is what let it confabulate Discord/WhatsApp/training-recipe
    subsystems on an agent CLI.
    """
    collection = get_collection(repo_id)
    results = collection.get(
        limit=profile.chroma_fetch_limit,
        include=["documents", "metadatas"],
    )
    docs = results.get("documents") or []
    metas = results.get("metadatas") or []

    out: list[dict] = []
    seen: set[tuple] = set()

    def _push(doc: str, meta: dict) -> None:
        key = (meta.get("file_path", ""), meta.get("start_line", 0))
        if key in seen:
            return
        seen.add(key)
        out.append({"text": doc, "metadata": meta})

    manifest_lc = {n.lower() for n in _MANIFEST_FILE_NAMES}
    for doc, meta in zip(docs, metas):
        fp = (meta.get("file_path") or "")
        name_lc = fp.rsplit("/", 1)[-1].lower()
        if name_lc in manifest_lc or name_lc.startswith("readme"):
            _push(doc, meta)

    # Cap tracks profile.sample_cap so huge repos get enough manifest/README
    # context to actually distinguish their subsystems.
    return out[:profile.sample_cap]


def _top_dir_counts(all_files: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for f in all_files:
        top = f.split("/", 1)[0] if "/" in f else "(root)"
        counts[top] = counts.get(top, 0) + 1
    return counts


def _build_overview_prompt(
    all_files: list[str],
    chunks: list[dict],
    profile: _SizeProfile,
) -> str:
    counts = _top_dir_counts(all_files)
    dir_map = "\n".join(
        f"  {top}/  ({n} files)"
        for top, n in sorted(counts.items(), key=lambda kv: -kv[1])
        if not top.startswith(".") and top.lower() not in {"node_modules", "dist", "build", "target", "venv", "env", "__pycache__"}
    )

    chunks_block = ""
    for chunk in chunks:
        meta = chunk["metadata"]
        chunks_block += f"[{meta.get('file_path', '')}:{meta.get('start_line', 1)}]\n"
        chunks_block += f"```{meta.get('language','')}\n{chunk['text'][:1200]}\n```\n\n"

    return f"""You are designing a TOP-LEVEL ARCHITECTURE OVERVIEW of a large repository.

The user will see THIS overview first; each subsystem you emit becomes a node
that is later drilled down into a detailed mini-architecture. Your job is to
identify the high-level subsystems and the relationships between them — NOT to
describe individual files.

REPO SIZE SIGNAL: {profile.file_count} indexed files across {profile.top_dir_count} top-level packages
(size tier: {profile.tier}). Target {profile.overview_target} subsystem nodes — fewer means
you are lumping; more means you are not actually clustering.

TOP-LEVEL DIRECTORY MAP (sorted by file count):
{dir_map}

REPRESENTATIVE FILES (manifests + READMEs at any depth):
{chunks_block}

Output ONE JSON object — no markdown fences, no commentary:

{{
  "architecture": {{
    "pattern": "<canonical pattern that fits this repo, e.g. 'Game Engine + Plugin Hosts', 'Layered Web Service', 'CLI + Library', 'Monorepo of N microservices'>",
    "style": "<short style descriptor>",
    "summary": "<1-2 sentences on how the subsystems compose into the whole>",
    "layers": ["<ordered tier names actually present>"]
  }},
  "components": [
    {{
      "id": "<short_snake_case_id>",
      "label": "<Subsystem Name (one-line action phrase)>",
      "kind": "ui|service|database|external|queue|worker|cache",
      "tier": "client|presentation|api_gateway|application|domain|integration|data|infrastructure",
      "description": "<2-3 sentences naming concrete modules/responsibilities the subsystem owns>",
      "tech": ["<stack signals from manifests/imports>", ...],
      "responsibilities": ["<verb-led bullet>", ...],
      "is_subsystem": true,
      "root_paths": ["<top-level or two-level path prefix from the directory map>", ...],
      "files": ["<top README, manifest, or entry point inside this subsystem>"]
    }}
  ],
  "edges": [
    {{
      "id": "<short_edge_id>",
      "from": "<subsystem id>",
      "to": "<subsystem id>",
      "label": "<short cross-subsystem call shape>",
      "protocol": "HTTP/JSON|SDK|fs|subprocess|in-process|...",
      "sync": "sync|async",
      "data": "<short payload phrase>"
    }}
  ]
}}

Rules:
- Each component MUST have is_subsystem=true and at least one entry in root_paths.
- root_paths MUST be REAL top-level (or two-level) path prefixes that appear in
  the DIRECTORY MAP above. Do NOT invent paths.
- Subsystems should partition the codebase: every architecturally meaningful
  top-level dir from the map should be claimed by exactly one subsystem (or
  flagged as kind=external if it's a vendored third-party tree).
- Edges connect SUBSYSTEMS only — within-subsystem detail comes later.
- Aim for {profile.overview_target} subsystems. Lump trivial helper folders into the
  subsystem that uses them; split when one folder genuinely contains two
  unrelated systems.
- Name technologies, frameworks, and modules ONLY from what the manifests and
  READMEs actually show. No inventions.
- Dev/build tooling — linters (eslint, oxlint, ruff, prettier, oxfmt),
  formatters, test runners (vitest, jest, pytest, playwright), CI/CD configs
  (.github/workflows, Dockerfiles used only for CI), docs site generators
  (mdx, docusaurus, mkdocs), and release tooling — must NOT each get its own
  peer subsystem alongside the runtime architecture. If they belong in the
  diagram at all, collapse them into ONE subsystem named "Dev Tooling" with
  kind=infrastructure. The runtime path (entry points, request/turn loop,
  storage, external integrations) is what the user is here to understand;
  scattering lint/test/docs as peer nodes obscures it.

JSON:"""


def _generate_top_level_overview(
    repo_id: str,
    all_files: list[str],
    profile: _SizeProfile,
) -> dict:
    _push_flow_event(
        repo_id, "overview.start",
        f"Sampling repository ({profile.file_count} files, "
        f"{profile.top_dir_count} top-level packages)…",
        tier=profile.tier,
    )
    chunks = _sample_for_overview(repo_id, profile)
    _push_flow_event(
        repo_id, "overview.sampled",
        f"Read {len(chunks)} manifest/README chunks for grounding",
        chunk_count=len(chunks),
    )
    prompt = _build_overview_prompt(all_files, chunks, profile)

    from agent import _repo_identity_blurb
    id_blurb = _repo_identity_blurb(repo_id)
    if id_blurb:
        prompt = id_blurb + "\n" + prompt

    llm = get_llm("system_diagram")
    _push_flow_event(
        repo_id, "overview.llm_start",
        f"Asking model to design top-level subsystems "
        f"(target {profile.overview_target})…",
    )
    try:
        raw = str(llm.complete(prompt))
    except Exception as e:
        _push_flow_event(repo_id, "overview.error", f"Model call failed: {str(e)[:200]}")
        raise HTTPException(
            status_code=502,
            detail={"message": "Top-level overview model call failed.", "raw": str(e)[:800]},
        ) from e

    parsed = _parse_json_from_llm(raw)
    if not parsed or not isinstance(parsed.get("components"), list) or not isinstance(parsed.get("edges"), list):
        print(f"[overview] invalid JSON for repo {repo_id} (len={len(raw)}):\n{raw[:2000]}",
              file=sys.stderr, flush=True)
        _push_flow_event(repo_id, "overview.error", "Model returned invalid JSON")
        raise HTTPException(
            status_code=502,
            detail={"message": "Overview model returned invalid JSON.", "raw": raw[:1500]},
        )
    _push_flow_event(
        repo_id, "overview.parsed",
        f"Model proposed {len(parsed.get('components') or [])} subsystems, "
        f"{len(parsed.get('edges') or [])} cross-edges",
        component_count=len(parsed.get("components") or []),
        edge_count=len(parsed.get("edges") or []),
    )

    # Capture is_subsystem + root_paths BEFORE normalization (which strips
    # unknown fields), then merge them back onto the normalized components.
    extras_by_id: dict[str, dict] = {}
    for c in parsed.get("components") or []:
        if not isinstance(c, dict):
            continue
        cid = str(c.get("id") or "").strip()
        if not cid:
            continue
        rp = c.get("root_paths") or []
        rp = [p.strip() for p in rp if isinstance(p, str) and p.strip()]
        extras_by_id[cid] = {
            "is_subsystem": bool(c.get("is_subsystem")),
            "root_paths": rp,
        }

    normalized = _normalize_parsed_doc(parsed, repo_id)
    for nc in normalized.get("components") or []:
        extras = extras_by_id.get(nc["id"]) or {}
        if extras.get("is_subsystem") and extras.get("root_paths"):
            nc["is_subsystem"] = True
            nc["root_paths"] = extras["root_paths"]

    pre_count = len(normalized.get("components") or [])
    _verify_overview(normalized, all_files, repo_id)
    post_count = len(normalized.get("components") or [])
    dropped = pre_count - post_count
    if dropped > 0:
        _push_flow_event(
            repo_id, "overview.verified",
            f"Verified paths against indexed files (dropped {dropped} hallucinated)",
            kept=post_count, dropped=dropped,
        )
    else:
        _push_flow_event(
            repo_id, "overview.verified",
            f"Verified {post_count} subsystems against indexed files",
            kept=post_count, dropped=0,
        )

    normalized["hierarchical"] = True
    _push_flow_event(
        repo_id, "overview.done",
        f"Top-level architecture ready ({post_count} subsystems)",
        component_count=post_count,
    )
    return normalized


def _verify_overview(overview: dict, all_files: list[str], repo_id: str) -> None:
    """Drop hallucinated subsystems and their incident edges, in place.

    A subsystem is kept iff at least one of its `root_paths` is a real prefix
    in the indexed file list, OR at least one entry in `files` is an indexed
    path. External components (kind=external) are kept regardless — their
    referents live outside the repo and have no resident files.

    `root_paths` and `files` are also pruned to only verified entries so that
    downstream consumers (`_files_for_subsystem`, the subsystem fan-out) never
    chase invented paths.
    """
    if not all_files:
        return  # no file list to verify against — better to show LLM output than nothing
    files_set = set(all_files)

    def _root_has_files(root: str) -> bool:
        r = (root or "").strip().strip("/")
        if not r:
            return False
        if r in files_set:
            return True
        prefix = r + "/"
        return any(f.startswith(prefix) for f in files_set)

    components = overview.get("components") or []
    kept: list[dict] = []
    dropped: list[str] = []
    for c in components:
        if not isinstance(c, dict):
            continue
        if (c.get("kind") or "").lower() == "external":
            kept.append(c)
            continue
        roots = [r for r in (c.get("root_paths") or []) if isinstance(r, str)]
        verified_roots = [r for r in roots if _root_has_files(r)]
        files = [f for f in (c.get("files") or []) if isinstance(f, str)]
        verified_files = [f for f in files if f in files_set]
        if not verified_roots and not verified_files:
            dropped.append(c.get("id") or "?")
            continue
        c["root_paths"] = verified_roots
        c["files"] = verified_files
        kept.append(c)

    if dropped:
        print(f"[overview] {repo_id}: dropped {len(dropped)} hallucinated "
              f"subsystem(s) with no indexed files: {dropped}",
              file=sys.stderr, flush=True)

    valid_ids = {c.get("id") for c in kept}
    edges = overview.get("edges") or []
    overview["edges"] = [
        e for e in edges
        if isinstance(e, dict)
        and e.get("from") in valid_ids
        and e.get("to") in valid_ids
    ]
    overview["components"] = kept


def _files_for_subsystem(subsystem: dict, all_files: list[str]) -> list[str]:
    roots = subsystem.get("root_paths") or []
    if not roots:
        return []
    norm_roots: list[str] = []
    for r in roots:
        if not isinstance(r, str):
            continue
        r2 = r.strip().strip("/")
        if r2:
            norm_roots.append(r2)
    if not norm_roots:
        return []
    out: list[str] = []
    for f in all_files:
        for r in norm_roots:
            if f == r or f.startswith(r + "/"):
                out.append(f)
                break
    return out


def _sample_chunks_for_subsystem(repo_id: str, files_subset: list[str]) -> list[dict]:
    """Sample chunks from chroma but filter to the subsystem's files.

    Buckets by 2-level path so a subsystem with multiple submodules sends
    chunks from each submodule rather than collapsing to one. Code preferred
    over docs.
    """
    if not files_subset:
        return []
    files_set = set(files_subset)
    collection = get_collection(repo_id)
    results = collection.get(limit=8000, include=["documents", "metadatas"])
    docs = results.get("documents") or []
    metas = results.get("metadatas") or []

    by_bucket: dict[str, list[tuple[str, dict]]] = {}
    for doc, meta in zip(docs, metas):
        fp = meta.get("file_path") or ""
        if fp not in files_set:
            continue
        parts = fp.split("/")
        bucket = "/".join(parts[:3]) if len(parts) >= 3 else "/".join(parts[:2]) if len(parts) >= 2 else parts[0]
        by_bucket.setdefault(bucket, []).append((doc, meta))

    bucket_order = sorted(by_bucket.items(), key=lambda kv: -len(kv[1]))
    for _, items in bucket_order:
        items.sort(key=lambda dm: (0 if _is_code_meta(dm[1]) else 1))

    out: list[dict] = []
    seen: set[tuple] = set()
    for round_idx in range(_SUBSYSTEM_BUCKET_CAP):
        for _, items in bucket_order:
            if round_idx >= len(items):
                continue
            doc, meta = items[round_idx]
            key = (meta.get("file_path", ""), meta.get("start_line", 0))
            if key in seen:
                continue
            seen.add(key)
            out.append({"text": doc, "metadata": meta})
            if len(out) >= _SUBSYSTEM_SAMPLE_CAP:
                return out
    return out


def _build_subsystem_prompt(
    subsystem: dict,
    files: list[str],
    chunks: list[dict],
) -> str:
    chunks_block = ""
    for chunk in chunks:
        meta = chunk["metadata"]
        chunks_block += f"[{meta.get('file_path', '')}:{meta.get('start_line', 1)}]\n"
        chunks_block += f"```{meta.get('language','')}\n{chunk['text'][:1500]}\n```\n\n"

    files_block = "\n".join(files[:200])
    roots_str = ", ".join(subsystem.get("root_paths") or [])

    return f"""You are producing a DETAILED MINI-ARCHITECTURE for ONE SUBSYSTEM of a larger
repository. The user has just seen the top-level overview and clicked into
this subsystem; they want to understand its INTERNAL components.

SUBSYSTEM: {subsystem.get('label') or subsystem.get('id')}
ID:        {subsystem.get('id')}
ROOTS:     {roots_str}
SUMMARY:   {subsystem.get('description') or '(no overview description)'}

ONLY emit components and edges that live INSIDE this subsystem (i.e. backed by
files under the roots above). Do NOT include components that live in other
subsystems — those will appear as cross-subsystem edges in the overview, not here.

SUBSYSTEM FILE LIST (first 200):
{files_block}

REPRESENTATIVE CODE SAMPLES from this subsystem:
{chunks_block}

Output ONE JSON object — no markdown fences, no commentary:

{{
  "components": [
    {{
      "id": "<short_snake_case>",
      "label": "<Component name (action phrase)>",
      "kind": "ui|service|database|external|queue|worker|cache",
      "tier": "client|presentation|api_gateway|application|domain|integration|data|infrastructure",
      "description": "<2-3 sentences naming concrete classes/functions/files>",
      "tech": ["<specific lib/framework/model>", ...],
      "responsibilities": ["<verb-led bullet>", ...],
      "files": ["<relative file path inside this subsystem>"]
    }}
  ],
  "edges": [
    {{
      "id": "<short_edge_id>",
      "from": "<component id>",
      "to": "<component id>",
      "label": "<short call shape>",
      "protocol": "HTTP/JSON|in-process|fs|subprocess|...",
      "sync": "sync|async",
      "data": "<short payload phrase>"
    }}
  ]
}}

Rules:
- {_SUBSYSTEM_TARGET_RANGE} components total.
- All file paths must come from the SUBSYSTEM FILE LIST above.
- Edges are within-subsystem only.
- Name technologies ONLY from imports/manifests/code visible above. No inventions.
- Keep description and responsibilities tight so the JSON does not truncate.

JSON:"""


def _generate_subsystem_detail(
    repo_id: str,
    subsystem: dict,
    all_files: list[str],
) -> dict:
    sid = subsystem.get("id") or ""
    files = _files_for_subsystem(subsystem, all_files)
    if not files:
        return {
            "subsystem_id": sid,
            "subsystem_label": subsystem.get("label"),
            "components": [],
            "edges": [],
            "note": "Subsystem has no files matching its root_paths — overview likely emitted bad paths.",
        }

    chunks = _sample_chunks_for_subsystem(repo_id, files)
    prompt = _build_subsystem_prompt(subsystem, files, chunks)

    llm = get_llm("system_diagram")
    raw = str(llm.complete(prompt))
    parsed = _parse_json_from_llm(raw)
    if not parsed or not isinstance(parsed.get("components"), list):
        return {
            "subsystem_id": sid,
            "subsystem_label": subsystem.get("label"),
            "components": [],
            "edges": [],
            "error": "subsystem JSON parse failed",
            "raw": raw[:1500],
        }

    if not isinstance(parsed.get("edges"), list):
        parsed["edges"] = []

    norm = _normalize_parsed_doc(
        {"architecture": {}, "components": parsed["components"], "edges": parsed["edges"]},
        repo_id,
    )
    return {
        "subsystem_id": sid,
        "subsystem_label": subsystem.get("label"),
        "root_paths": subsystem.get("root_paths") or [],
        "components": norm["components"],
        "edges": norm["edges"],
    }


def _run_subsystem_fanout(
    repo_id: str,
    subsystems: list[dict],
    all_files: list[str],
) -> None:
    """Run subsystem detail jobs in parallel. Called from a daemon thread.

    Skips any subsystem whose detail file already exists. Errors are recorded
    in the per-subsystem job tracker but do not stop the others.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    sub_dir = _subsystem_dir(repo_id)
    sub_dir.mkdir(parents=True, exist_ok=True)

    todo: list[dict] = []
    for s in subsystems:
        if not s.get("is_subsystem"):
            continue
        sid = s.get("id")
        if not sid:
            continue
        if _subsystem_path(repo_id, sid).exists():
            _set_subsystem_job(repo_id, sid, status="done", error=None)
            continue
        _set_subsystem_job(repo_id, sid, status="running", error=None)
        todo.append(s)

    if not todo:
        return

    print(f"[subsystem_fanout] {repo_id}: dispatching {len(todo)} subsystems "
          f"(concurrency={_SUBSYSTEM_FANOUT_CONCURRENCY})", file=sys.stderr, flush=True)

    label_by_id = {s["id"]: (s.get("label") or s["id"]) for s in todo}
    _push_flow_event(
        repo_id, "fanout.dispatch",
        f"Drilling into {len(todo)} subsystems in parallel "
        f"(concurrency {_SUBSYSTEM_FANOUT_CONCURRENCY})…",
        total=len(todo),
    )

    def _one(s: dict) -> tuple[str, dict | None, str | None]:
        sid = s["id"]
        _push_flow_event(
            repo_id, "subsystem.start",
            f"Exploring {label_by_id.get(sid, sid)}…",
            subsystem_id=sid, subsystem_label=label_by_id.get(sid, sid),
        )
        try:
            result = _generate_subsystem_detail(repo_id, s, all_files)
            return sid, result, None
        except Exception as exc:
            return sid, None, str(exc)

    with ThreadPoolExecutor(max_workers=_SUBSYSTEM_FANOUT_CONCURRENCY) as ex:
        futs = {ex.submit(_one, s): s["id"] for s in todo}
        for fut in as_completed(futs):
            sid = futs[fut]
            label = label_by_id.get(sid, sid)
            try:
                got_sid, result, err = fut.result()
            except Exception as exc:
                _set_subsystem_job(repo_id, sid, status="error", error=str(exc))
                _push_flow_event(
                    repo_id, "subsystem.error",
                    f"{label} failed: {str(exc)[:160]}",
                    subsystem_id=sid, subsystem_label=label,
                )
                continue
            if err is not None:
                print(f"[subsystem_fanout] {repo_id}/{sid} failed: {err}",
                      file=sys.stderr, flush=True)
                _set_subsystem_job(repo_id, sid, status="error", error=err)
                _push_flow_event(
                    repo_id, "subsystem.error",
                    f"{label} failed: {str(err)[:160]}",
                    subsystem_id=sid, subsystem_label=label,
                )
                continue
            try:
                with open(_subsystem_path(repo_id, got_sid), "w", encoding="utf-8") as f:
                    json.dump(result, f, indent=2)
                _set_subsystem_job(repo_id, got_sid, status="done", error=None)
                comp_count = len(result.get("components") or [])
                print(f"[subsystem_fanout] {repo_id}/{got_sid} done "
                      f"(components={comp_count})",
                      file=sys.stderr, flush=True)
                _push_flow_event(
                    repo_id, "subsystem.done",
                    f"{label} ready ({comp_count} components)",
                    subsystem_id=got_sid, subsystem_label=label,
                    component_count=comp_count,
                )
            except OSError as exc:
                _set_subsystem_job(repo_id, got_sid, status="error", error=str(exc))
                _push_flow_event(
                    repo_id, "subsystem.error",
                    f"{label} failed to write cache: {str(exc)[:160]}",
                    subsystem_id=got_sid, subsystem_label=label,
                )

    _push_flow_event(
        repo_id, "fanout.done",
        f"All {len(todo)} subsystem details ready",
        total=len(todo),
    )
    if is_cancelled(repo_id):  # deleted while this was running
        delete_derived_files(repo_id)


def _augment_overview_with_subsystem_status(overview: dict, repo_id: str) -> dict:
    """Return a copy of the overview with each subsystem component annotated
    with its current detail-generation status (pending/running/done/error)."""
    if not overview.get("hierarchical"):
        return overview
    out = json.loads(json.dumps(overview))
    for c in out.get("components") or []:
        if not c.get("is_subsystem"):
            continue
        sid = c.get("id")
        if not sid:
            continue
        if _subsystem_path(repo_id, sid).exists():
            c["subsystem_status"] = "done"
            continue
        job = _get_subsystem_job(repo_id, sid)
        c["subsystem_status"] = (job or {}).get("status") or "pending"
        if job and job.get("error"):
            c["subsystem_error"] = str(job["error"])[:300]
    return out


def _generate_system_doc_hierarchical(
    repo_id: str,
    all_files: list[str],
    profile: _SizeProfile,
) -> dict:
    """Hierarchical pipeline for large/huge repos:
      1. Generate the top-level overview synchronously (~30s).
      2. Save it to deps/{repo_id}_system.json.
      3. Spawn a daemon thread that fans out subsystem detail jobs in parallel.
      4. Return the overview annotated with initial subsystem statuses.
    """
    print(f"[system_diagram] {repo_id}: hierarchical path (tier={profile.tier} "
          f"files={profile.file_count} top_dirs={profile.top_dir_count})",
          file=sys.stderr, flush=True)

    overview = _generate_top_level_overview(repo_id, all_files, profile)

    _DEPS_DIR.mkdir(exist_ok=True)
    cache_path = _DEPS_DIR / f"{repo_id}_system.json"
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(overview, f, indent=2)

    subsystems = [c for c in (overview.get("components") or []) if c.get("is_subsystem")]
    if subsystems:
        # Wipe previous fan-out state so stale "done" entries from a prior
        # generation don't mask new pending work.
        _clear_subsystem_jobs(repo_id)
        for s in subsystems:
            sid = s.get("id")
            if sid:
                _set_subsystem_job(repo_id, sid, status="pending", error=None)
        t = threading.Thread(
            target=_run_subsystem_fanout,
            args=(repo_id, subsystems, all_files),
            daemon=True,
            name=f"subsystem-fanout-{repo_id}",
        )
        t.start()
        print(f"[system_diagram] {repo_id}: dispatched fan-out for "
              f"{len(subsystems)} subsystems", file=sys.stderr, flush=True)

    return _augment_overview_with_subsystem_status(overview, repo_id)


def _run_single_subsystem(
    repo_id: str,
    subsystem: dict,
    all_files: list[str],
) -> None:
    """Background runner used when a user requests a subsystem that wasn't
    generated by the original fan-out (e.g. server restarted)."""
    sid = subsystem.get("id") or ""
    label = subsystem.get("label") or sid
    sub_dir = _subsystem_dir(repo_id)
    sub_dir.mkdir(parents=True, exist_ok=True)
    _push_flow_event(
        repo_id, "subsystem.start",
        f"Exploring {label}…",
        subsystem_id=sid, subsystem_label=label,
    )
    try:
        result = _generate_subsystem_detail(repo_id, subsystem, all_files)
        with open(_subsystem_path(repo_id, sid), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        _set_subsystem_job(repo_id, sid, status="done", error=None)
        _push_flow_event(
            repo_id, "subsystem.done",
            f"{label} ready ({len(result.get('components') or [])} components)",
            subsystem_id=sid, subsystem_label=label,
            component_count=len(result.get("components") or []),
        )
    except Exception as exc:
        _set_subsystem_job(repo_id, sid, status="error", error=str(exc))
        _push_flow_event(
            repo_id, "subsystem.error",
            f"{label} failed: {str(exc)[:160]}",
            subsystem_id=sid, subsystem_label=label,
        )


# ── Deterministic Mermaid renderer ───────────────────────────────────────────
#
# The Flow tab used to spin up an agentic generator that took 2-7 minutes on
# large repos. Since the System overview already has every component, edge,
# tier, sync/async marker, and subsystem cluster we need, we can render the
# Mermaid view of that data deterministically — no new LLM call. Subsystem
# flow detail is likewise rendered from the System fan-out's subsystem cache.

# Characters that break Mermaid label parsing inside `["..."]` brackets.
_MERMAID_LABEL_BAD_RE = re.compile(r'["\n\r]+')


def _mermaid_label(text: str, *, max_len: int = 80) -> str:
    """Sanitize a string for use inside a Mermaid `["..."]` label.

    Mermaid is whitespace-sensitive and dies on raw quotes/newlines. We strip
    those, collapse internal whitespace, and cap length so a verbose label
    doesn't blow up the diagram width.
    """
    if not text:
        return ""
    s = _MERMAID_LABEL_BAD_RE.sub(" ", str(text))
    s = re.sub(r"\s+", " ", s).strip()
    s = s.replace("|", "/").replace("`", "'")
    if len(s) > max_len:
        s = s[: max_len - 1].rstrip() + "…"
    return s


_MERMAID_ID_BAD_RE = re.compile(r"[^a-zA-Z0-9_]")


def _mermaid_id(component_id: str) -> str:
    """Mermaid node ids must be alphanumeric + underscore. Sanitize defensively
    in case a component id slipped through with a hyphen, dot, etc."""
    cleaned = _MERMAID_ID_BAD_RE.sub("_", component_id or "n")
    if not cleaned or not cleaned[0].isalpha():
        cleaned = "n_" + cleaned
    return cleaned


def _render_mermaid_from_components(
    components: list[dict],
    edges: list[dict],
    *,
    group_by_tier: bool = True,
    mark_subsystems: bool = True,
) -> str:
    """Emit a `graph TD` Mermaid diagram from System-tab-shape JSON.

    - Groups nodes by tier when `group_by_tier=True` and >1 tier is present.
    - Subsystem nodes (is_subsystem=true) get a dashed-border classDef so the
      Flow tab matches the System tab's visual cue for "drill in here".
    - Async edges use `-.->` per the existing Flow-tab convention.
    """
    if not components:
        return "graph TD\n  empty[\"(no components)\"]"

    lines: list[str] = ["graph TD"]
    id_map: dict[str, str] = {c["id"]: _mermaid_id(c["id"]) for c in components if c.get("id")}

    def _node_decl(c: dict) -> str:
        nid = id_map.get(c.get("id", ""))
        if not nid:
            return ""
        label = _mermaid_label(c.get("label") or c.get("id") or "")
        tech = ", ".join(t for t in (c.get("tech") or [])[:3] if isinstance(t, str))
        body = label
        if tech:
            body = f"{label}<br/><i>{_mermaid_label(tech, max_len=60)}</i>"
        return f'{nid}["{body}"]'

    if group_by_tier:
        by_tier: dict[str, list[dict]] = {}
        for c in components:
            t = (c.get("tier") or "application").strip() or "application"
            by_tier.setdefault(t, []).append(c)
    else:
        by_tier = {"_all": list(components)}

    if len(by_tier) > 1:
        # Subgraph per tier.
        tier_order = [
            "client", "presentation", "api_gateway", "application",
            "domain", "integration", "data", "infrastructure",
        ]
        ordered_tiers = [t for t in tier_order if t in by_tier]
        ordered_tiers += [t for t in by_tier if t not in tier_order]
        for tier in ordered_tiers:
            comps = by_tier[tier]
            tier_label = tier.replace("_", " ").title()
            # Prefix the subgraph id so it can't collide with a component id
            # of the same name (e.g. tier "api_gateway" + component "api_gateway").
            lines.append(f'  subgraph tier_{_mermaid_id(tier)}["{tier_label}"]')
            for c in comps:
                decl = _node_decl(c)
                if decl:
                    lines.append(f"    {decl}")
            lines.append("  end")
    else:
        for c in components:
            decl = _node_decl(c)
            if decl:
                lines.append(f"  {decl}")

    for e in edges:
        a = id_map.get(e.get("from") or "")
        b = id_map.get(e.get("to") or "")
        if not a or not b:
            continue
        sync = (e.get("sync") or "sync").strip().lower()
        arrow = "-.->" if sync == "async" else "-->"
        edge_label = _mermaid_label(e.get("label") or "", max_len=46)
        if edge_label:
            lines.append(f'  {a} {arrow}|"{edge_label}"| {b}')
        else:
            lines.append(f"  {a} {arrow} {b}")

    if mark_subsystems:
        sub_ids = [id_map[c["id"]] for c in components if c.get("is_subsystem") and c.get("id") in id_map]
        if sub_ids:
            lines.append("  classDef subsystem stroke-dasharray:5 4,stroke-width:2px,fill:#1f1f33,stroke:#bb9af7")
            lines.append(f"  class {','.join(sub_ids)} subsystem")

    return "\n".join(lines)


def _render_overview_mermaid(overview: dict) -> str:
    return _render_mermaid_from_components(
        overview.get("components") or [],
        overview.get("edges") or [],
        group_by_tier=True,
        mark_subsystems=True,
    )


def _render_subsystem_mermaid(detail: dict) -> str:
    # Subsystem details are usually small enough that tier-subgraphs add
    # visual noise. Skip the grouping for cleaner output.
    return _render_mermaid_from_components(
        detail.get("components") or [],
        detail.get("edges") or [],
        group_by_tier=False,
        mark_subsystems=False,
    )


def _generate_system_doc(repo_id: str) -> dict:
    """Legacy one-shot generator powering the original D3 System tab.

    Samples representative chunks, sends a single LLM call, parses + normalizes
    the resulting components/edges JSON. Caches to deps/{repo_id}_system.json.

    The newer agentic Mermaid generator lives in `_generate_system_flow_doc`
    and writes to deps/{repo_id}_system_flow.json.
    """
    files_path = _DEPS_DIR / f"{repo_id}_files.json"
    if not files_path.exists():
        raise HTTPException(status_code=404, detail="File list missing — re-index repo")

    with open(files_path, "r", encoding="utf-8") as f:
        all_files = json.load(f)

    profile = _size_profile_from_files(all_files or [])
    print(
        f"[system_diagram] {repo_id}: tier={profile.tier} files={profile.file_count} "
        f"top_dirs={profile.top_dir_count} sample_cap={profile.sample_cap} "
        f"bucket_cap={profile.bucket_cap} target={profile.target_components}",
        file=sys.stderr, flush=True,
    )

    # Every repo goes through the hierarchical generator: a fast top-level
    # overview returns to the user immediately while detailed per-subsystem
    # diagrams fan out in the background. The per-tier overview_target keeps
    # tiny repos from being over-decomposed.
    return _generate_system_doc_hierarchical(repo_id, all_files, profile)

    # NOTE: the legacy single-call path below is unreachable but kept around
    # so we can re-enable it for a tier (e.g. tiny) without rewriting if the
    # hierarchical pipeline turns out to overshoot for very small repos.
    chunks = _sample_chunks_for_system(repo_id, profile=profile)
    prompt = _build_system_prompt(all_files, chunks, profile)

    # Prepend the indexed-repo identity hint so the model doesn't confuse the
    # host product (this chat app) with the repo it's actually diagramming.
    from agent import _repo_identity_blurb
    id_blurb = _repo_identity_blurb(repo_id)
    if id_blurb:
        prompt = id_blurb + "\n" + prompt

    llm = get_llm("system_diagram")
    try:
        raw = str(llm.complete(prompt))
    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail={"message": "System diagram model call failed.", "raw": str(e)[:800]},
        ) from e

    parsed = _parse_json_from_llm(raw)
    if not parsed or not isinstance(parsed.get("components"), list) or not isinstance(parsed.get("edges"), list):
        print(f"[system_diagram] invalid JSON for repo {repo_id} (len={len(raw)}):\n{raw[:2000]}",
              file=sys.stderr, flush=True)
        raise HTTPException(
            status_code=502,
            detail={"message": "Nemotron returned invalid system JSON.", "raw": raw[:1500]},
        )

    normalized = _normalize_parsed_doc(parsed, repo_id)
    _DEPS_DIR.mkdir(exist_ok=True)
    cache_path = _DEPS_DIR / f"{repo_id}_system.json"
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(normalized, f, indent=2)
    return normalized


def _generate_system_flow_doc(repo_id: str) -> dict:
    """Hierarchical Flow generator: render Mermaid from the System overview.

    The System overview already has components, edges, sync/async markers,
    and subsystem clustering — i.e. everything needed to draw the Flow tab's
    Mermaid diagram. Rather than spinning up a separate agentic generator
    (the old path took 2-7 minutes on big repos), we just render Mermaid
    deterministically from the cached overview JSON. Subsystem flow detail
    is likewise rendered from the System fan-out's per-subsystem cache as
    those become available.

    Wall-clock cost: a few ms once the System overview exists. If the System
    overview hasn't been generated yet, this triggers it synchronously
    (~30s for the overview itself; subsystem fan-out continues in the
    background as usual).
    """
    overview_path = _DEPS_DIR / f"{repo_id}_system.json"
    if not overview_path.exists():
        # Reuses the System tab's cache + fan-out infrastructure. The user
        # pays the System overview cost once, regardless of which tab they
        # opened first.
        _clear_flow_events(repo_id)
        _push_flow_event(repo_id, "kickoff", "Starting architecture analysis…")
        _generate_system_doc(repo_id)

    with open(overview_path, "r", encoding="utf-8") as f:
        overview = json.load(f)

    flow_doc = {
        "repo_id": repo_id,
        "architecture": overview.get("architecture") or {},
        "components": overview.get("components") or [],
        "edges": overview.get("edges") or [],
        "mermaid": _render_overview_mermaid(overview),
        "hierarchical": bool(overview.get("hierarchical")),
        "is_overview": True,
    }

    _DEPS_DIR.mkdir(exist_ok=True)
    cache_path = _DEPS_DIR / f"{repo_id}_system_flow.json"
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(flow_doc, f, indent=2)

    # Annotate subsystem statuses on the live response so the frontend can
    # paint pending/ready badges immediately. Stays out of the cache so the
    # cache reflects the rendered diagram, not a point-in-time job snapshot.
    if flow_doc.get("hierarchical"):
        return _augment_overview_with_subsystem_status(flow_doc, repo_id)
    return flow_doc



@router.get("/system_flow/{repo_id}")
def get_system_flow(repo_id: RepoId):
    """Return the Flow tab's Mermaid view, rendered from the System overview.

    Synchronous because the rendering itself is deterministic and cheap. If
    the underlying System overview hasn't been generated yet, it gets
    generated synchronously here (~30s) — same wait the System tab pays.
    Subsystem fan-out continues in the background as usual.

    Always re-renders the Mermaid string from the cached overview so live
    edits to the overview (e.g. via /system/{repo}/regenerate) propagate.
    """
    if not collection_exists(repo_id):
        raise HTTPException(status_code=404, detail="Repo not indexed")
    return _generate_system_flow_doc(repo_id)


@router.post("/system_flow/{repo_id}/regenerate")
def regenerate_system_flow(repo_id: RepoId):
    """Force-rebuild the Flow tab.

    Since the Flow tab is now derived from the System overview, the only
    way to "regenerate" it is to regenerate the underlying System overview
    (which also wipes the subsystem cache + restarts fan-out). The Flow
    cache is then re-rendered from the new overview.
    """
    if not collection_exists(repo_id):
        raise HTTPException(status_code=404, detail="Repo not indexed")

    # Drop the System overview + subsystem cache so the regen takes effect.
    sys_cache = _DEPS_DIR / f"{repo_id}_system.json"
    sys_backup: str | None = None
    if sys_cache.exists():
        try:
            sys_backup = sys_cache.read_text(encoding="utf-8")
        except OSError:
            sys_backup = None
        sys_cache.unlink()
    sub_dir = _subsystem_dir(repo_id)
    if sub_dir.exists():
        for p in sub_dir.glob("*.json"):
            try:
                p.unlink()
            except OSError:
                pass
    _clear_subsystem_jobs(repo_id)
    _clear_flow_events(repo_id)
    _push_flow_event(repo_id, "kickoff", "Regenerating architecture from scratch…")
    flow_cache = _DEPS_DIR / f"{repo_id}_system_flow.json"
    if flow_cache.exists():
        try:
            flow_cache.unlink()
        except OSError:
            pass

    try:
        return _generate_system_flow_doc(repo_id)
    except HTTPException:
        # Restore the previous System overview so the rest of the app stays usable.
        if sys_backup is not None:
            try:
                _DEPS_DIR.mkdir(exist_ok=True)
                sys_cache.write_text(sys_backup, encoding="utf-8")
            except OSError:
                pass
        raise


@router.get("/system_flow/{repo_id}/events")
def get_system_flow_events(repo_id: RepoId, since: int = 0):
    """Long-polling endpoint that drives the live "watch the diagram build"
    overlay. Returns every event whose seq is greater than `since` plus the
    current next_seq the client should send back next time. Cheap (in-memory
    list lookup), so the frontend can poll at ~500ms during generation.

    The endpoint is open even when no generation is in progress — clients
    just see an empty list, which is the right behaviour after a cache hit
    (no events to replay).
    """
    if not collection_exists(repo_id):
        raise HTTPException(status_code=404, detail="Repo not indexed")
    events, next_seq = _get_flow_events_since(repo_id, since)
    overview_ready = (_DEPS_DIR / f"{repo_id}_system.json").exists()
    return {
        "events": events,
        "next_seq": next_seq,
        "overview_ready": overview_ready,
    }


@router.get("/system_flow/{repo_id}/status")
def get_system_flow_status(repo_id: RepoId):
    """Poll endpoint kept for backward compatibility with the old client.

    Since the new Flow generator is synchronous, "status" basically equals
    "does the cache exist". Subsystem-level progress is reported via the
    /system/{repo}/subsystems/status endpoint.
    """
    if not collection_exists(repo_id):
        raise HTTPException(status_code=404, detail="Repo not indexed")
    cache_path = _DEPS_DIR / f"{repo_id}_system_flow.json"
    if cache_path.exists():
        return {"status": "done"}
    return {"status": "idle"}


@router.get("/system_flow/{repo_id}/subsystem/{subsystem_id}")
def get_subsystem_flow(repo_id: RepoId, subsystem_id: str):
    """Return the Mermaid view of one subsystem.

    Mirrors GET /system/{repo}/subsystem/{id} but renders Mermaid from the
    cached System subsystem detail instead of returning the raw JSON.
    """
    if not collection_exists(repo_id):
        raise HTTPException(status_code=404, detail="Repo not indexed")

    overview_path = _DEPS_DIR / f"{repo_id}_system.json"
    if not overview_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Top-level overview not generated yet — open /system_flow/{repo_id} first",
        )

    detail_path = _subsystem_path(repo_id, subsystem_id)
    if detail_path.exists():
        try:
            with open(detail_path, "r", encoding="utf-8") as f:
                detail = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=502, detail=f"Subsystem cache unreadable: {exc}") from exc
        return {
            "subsystem_id": subsystem_id,
            "subsystem_label": detail.get("subsystem_label"),
            "components": detail.get("components") or [],
            "edges": detail.get("edges") or [],
            "mermaid": _render_subsystem_mermaid(detail),
        }

    job = _get_subsystem_job(repo_id, subsystem_id)
    if job and job.get("status") == "running":
        return JSONResponse(status_code=202, content={"status": "running"})
    if job and job.get("status") == "error":
        return JSONResponse(
            status_code=502,
            content={"status": "error", "error": str(job.get("error") or "")[:300]},
        )
    return JSONResponse(status_code=202, content={"status": "pending"})


@router.get("/system/{repo_id}")
def get_system(repo_id: RepoId):
    if not collection_exists(repo_id):
        raise HTTPException(status_code=404, detail="Repo not indexed")

    cache_path = _DEPS_DIR / f"{repo_id}_system.json"
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        # Hierarchical overviews need their per-subsystem statuses recomputed
        # on every fetch so the frontend sees fan-out progress live.
        return _augment_overview_with_subsystem_status(cached, repo_id)

    _clear_flow_events(repo_id)
    _push_flow_event(repo_id, "kickoff", "Starting architecture analysis…")
    return _generate_system_doc(repo_id)


@router.post("/system/{repo_id}/regenerate")
def regenerate_system(repo_id: RepoId):
    """Force-rebuild the system diagram, bypassing cache."""
    if not collection_exists(repo_id):
        raise HTTPException(status_code=404, detail="Repo not indexed")
    cache_path = _DEPS_DIR / f"{repo_id}_system.json"
    backup_text: str | None = None
    if cache_path.exists():
        try:
            backup_text = cache_path.read_text(encoding="utf-8")
        except OSError:
            backup_text = None
        cache_path.unlink()

    # Wipe the per-subsystem detail cache + in-memory job tracker so the new
    # overview's subsystems aren't shadowed by stale "done" entries.
    sub_dir = _subsystem_dir(repo_id)
    if sub_dir.exists():
        for p in sub_dir.glob("*.json"):
            try:
                p.unlink()
            except OSError:
                pass
    _clear_subsystem_jobs(repo_id)
    _clear_flow_events(repo_id)
    _push_flow_event(repo_id, "kickoff", "Regenerating architecture from scratch…")

    try:
        return _generate_system_doc(repo_id)
    except HTTPException:
        # Regeneration failed — restore previous cache so GET /system does not stay 502.
        if backup_text is not None:
            try:
                _DEPS_DIR.mkdir(exist_ok=True)
                cache_path.write_text(backup_text, encoding="utf-8")
            except OSError:
                pass
        raise


@router.get("/system/{repo_id}/subsystem/{subsystem_id}")
def get_subsystem(repo_id: RepoId, subsystem_id: str, background_tasks: BackgroundTasks):
    """Return one subsystem's mini-architecture.

    States:
      200 + body          — detail file is on disk, return it
      202 + {status:running} — fan-out is producing this subsystem; client should poll
      202 + {status:running} — first request after a server restart self-triggers
                                generation in the background
      502 + {status:error}   — last attempt errored; client can show the message

    Always require the top-level overview to exist first (it's the source of
    truth for which subsystem ids are legal and what their root_paths are).
    """
    if not collection_exists(repo_id):
        raise HTTPException(status_code=404, detail="Repo not indexed")

    overview_path = _DEPS_DIR / f"{repo_id}_system.json"
    if not overview_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Top-level overview not generated yet — open /system/{repo_id} first",
        )

    detail_path = _subsystem_path(repo_id, subsystem_id)
    if detail_path.exists():
        with open(detail_path, "r", encoding="utf-8") as f:
            return json.load(f)

    job = _get_subsystem_job(repo_id, subsystem_id)
    if job and job.get("status") == "running":
        return JSONResponse(status_code=202, content={"status": "running"})
    if job and job.get("status") == "error":
        return JSONResponse(
            status_code=502,
            content={"status": "error", "error": str(job.get("error") or "")[:300]},
        )

    # Either no job has ever run for this subsystem, or it was marked pending
    # but never dispatched (e.g. server restart). Self-trigger now.
    try:
        with open(overview_path, "r", encoding="utf-8") as f:
            overview = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=502, detail=f"Overview unreadable: {exc}") from exc

    subsystem = next(
        (
            c for c in (overview.get("components") or [])
            if c.get("is_subsystem") and c.get("id") == subsystem_id
        ),
        None,
    )
    if not subsystem:
        raise HTTPException(status_code=404, detail=f"Unknown subsystem '{subsystem_id}'")

    files_path = _DEPS_DIR / f"{repo_id}_files.json"
    if not files_path.exists():
        raise HTTPException(status_code=404, detail="File list missing — re-index repo")
    try:
        with open(files_path, "r", encoding="utf-8") as f:
            all_files = json.load(f) or []
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=502, detail=f"File list unreadable: {exc}") from exc

    _set_subsystem_job(repo_id, subsystem_id, status="running", error=None)
    background_tasks.add_task(_run_single_subsystem, repo_id, subsystem, all_files)
    return JSONResponse(status_code=202, content={"status": "running"})


@router.get("/system/{repo_id}/subsystems/status")
def get_subsystems_status(repo_id: RepoId):
    """Return one row per subsystem with its current generation status.

    Cheap polling endpoint — the frontend uses this to show per-card progress
    without re-parsing the full overview JSON each tick.
    """
    if not collection_exists(repo_id):
        raise HTTPException(status_code=404, detail="Repo not indexed")
    overview_path = _DEPS_DIR / f"{repo_id}_system.json"
    if not overview_path.exists():
        return {"hierarchical": False, "subsystems": []}
    try:
        with open(overview_path, "r", encoding="utf-8") as f:
            overview = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {"hierarchical": False, "subsystems": []}
    if not overview.get("hierarchical"):
        return {"hierarchical": False, "subsystems": []}

    out: list[dict] = []
    for c in overview.get("components") or []:
        if not c.get("is_subsystem"):
            continue
        sid = c.get("id")
        if not sid:
            continue
        if _subsystem_path(repo_id, sid).exists():
            status = "done"
            err = None
        else:
            job = _get_subsystem_job(repo_id, sid) or {}
            status = job.get("status") or "pending"
            err = job.get("error")
        out.append({
            "id": sid,
            "label": c.get("label"),
            "status": status,
            "error": str(err)[:300] if err else None,
        })
    return {"hierarchical": True, "subsystems": out}


# ── Narrative steps ──────────────────────────────────────────────────────────


class NarrativeRequest(BaseModel):
    question: str


def _retrieve_rag_chunks(repo_id: str, question: str, k: int = 5) -> list[dict]:
    """Mirror the embed -> Chroma -> rerank pipeline from query.py."""
    from llm import get_embed_adapter
    from query import _reranker  # lazy import avoids circular load

    adapter, _ = get_embed_adapter()
    query_embedding = adapter.embed(question)

    collection = get_collection(repo_id)
    count = collection.count()
    if count == 0:
        return []

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(12, count),
        include=["documents", "metadatas"],
    )
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    if not docs:
        return []

    pairs = [(question, doc) for doc in docs]
    scores = _reranker.predict(pairs)
    ranked = sorted(zip(scores, docs, metas), key=lambda x: float(x[0]), reverse=True)
    top = ranked[:k]
    return [{"text": doc, "metadata": meta, "score": float(s)} for s, doc, meta in top]


def _build_narrative_prompt(question: str, system_doc: dict, chunks: list[dict]) -> str:
    chunks_block = ""
    for c in chunks:
        m = c["metadata"]
        chunks_block += f"[{m.get('file_path', '')}:{m.get('start_line', 1)}]\n"
        chunks_block += f"```{m.get('language', '')}\n{c['text']}\n```\n\n"

    # Give the model the FULL edge shape so it knows exact from→to direction + payload.
    slim_components = [
        {
            "id": c["id"],
            "label": c["label"],
            "kind": c["kind"],
            "description": c.get("description", ""),
        }
        for c in system_doc.get("components", [])
    ]
    slim_edges = [
        {
            "id": e["id"],
            "from": e["from"],
            "to": e["to"],
            "label": e["label"],
            "protocol": e.get("protocol", ""),
            "data": e.get("data", ""),
        }
        for e in system_doc.get("edges", [])
    ]
    system_block = json.dumps({"components": slim_components, "edges": slim_edges}, indent=2)

    return f"""You are explaining how the system handles a specific request as a step-by-step
animated narrative. The UI will animate data flowing along ONE edge per step.

CRITICAL RULES — the animation must match real code behavior:
1. Each step animates exactly ONE edge from the SYSTEM DIAGRAM below.
2. `direction` MUST match the real data movement for that step:
   • "forward" = data flows from the edge's `from` component to its `to` component
     (e.g., a request being sent, a write, an outbound call).
   • "reverse" = data flows BACK along the same edge from `to` toward `from`
     (e.g., a response, a query result, an LLM returning tokens, embeddings
     returned to the caller).
3. When data goes OUT on an edge and then a RESPONSE comes back on the SAME
   edge, use TWO separate steps: one "forward", one "reverse".
4. `highlight` MUST include BOTH endpoint component ids of the animated edge.
5. `narration` MUST say what payload moves and in which direction (source → target).
6. Follow the ACTUAL processing pipeline: user input → API → retrieval/embedding →
   rerank → LLM → response back. Skip static asset delivery.
7. Do NOT invent components, edges, or file paths not in the diagram/context.

Respond with ONLY a single JSON object (no prose, no code fences):

{{
  "steps": [
    {{
      "narration": "<1-3 short sentences; reference source→target. May include `inline code`.>",
      "highlight": ["<component_id_A>", "<component_id_B>"],
      "animate": {{
        "edge": "<edge id from diagram>",
        "label": "<short payload label>",
        "direction": "forward" | "reverse"
      }},
      "citations": [{{ "file_path": "<path>", "start_line": <int>, "end_line": <int> }}]
    }}
  ]
}}

Additional guidelines:
- 5 to 10 steps — enough to cover the round-trip, including return flows.
- Include at least one citation per step when the step is about specific code.
- Strongly prefer citing code files (.py, .js, .ts) over docs or config.

SYSTEM DIAGRAM (components + directed edges with protocols/payloads):
{system_block}

CODE CONTEXT:
{chunks_block}

QUESTION: {question}

JSON:"""


@router.post("/narrative/{repo_id}")
def post_narrative(repo_id: RepoId, request: NarrativeRequest):
    if not collection_exists(repo_id):
        raise HTTPException(status_code=404, detail="Repo not indexed")

    cache_path = _DEPS_DIR / f"{repo_id}_system.json"
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            system_doc = json.load(f)
    else:
        system_doc = _generate_system_doc(repo_id)

    chunks = _retrieve_rag_chunks(repo_id, request.question)
    prompt = _build_narrative_prompt(request.question, system_doc, chunks)

    llm = get_llm("narrative")
    raw = str(llm.complete(prompt))

    parsed = _parse_json_from_llm(raw)
    if not parsed or not isinstance(parsed.get("steps"), list):
        raise HTTPException(
            status_code=502,
            detail={
                "message": "Nemotron returned invalid narrative JSON.",
                "raw": raw[:800],
            },
        )

    comp_ids = {c["id"] for c in system_doc.get("components", [])}
    edge_by_id = {
        e["id"]: e for e in system_doc.get("edges", [])
        if isinstance(e, dict) and isinstance(e.get("id"), str)
    }
    edge_ids = set(edge_by_id.keys())
    ql = (request.question or "").lower()
    static_question = any(
        tok in ql for tok in ("static", "asset", "css", "javascript", "js", "html", "frontend boot", "page load")
    )

    def _is_staticish(edge: dict) -> bool:
        txt = " ".join([
            str(edge.get("label") or ""),
            str(edge.get("protocol") or ""),
            str(edge.get("data") or ""),
        ]).lower()
        return any(tok in txt for tok in ("static", "asset", ".css", ".js", ".png", ".svg", "index.html", "favicon"))

    cleaned_steps = []
    for s in parsed["steps"]:
        highlight = [h for h in (s.get("highlight") or []) if h in comp_ids]
        animate = s.get("animate") or None

        # Validate: animate must be a dict pointing at a real edge.
        if animate and (not isinstance(animate, dict) or animate.get("edge") not in edge_ids):
            animate = None

        # Drop static-asset animations unless question is about statics.
        if animate:
            edge = edge_by_id.get(animate.get("edge"))
            if edge and (not static_question) and _is_staticish(edge):
                animate = None

        # Resolve direction and enforce highlight = both endpoints of the edge.
        if animate:
            edge = edge_by_id.get(animate.get("edge"))
            src = str(edge.get("from") or "") if edge else ""
            dst = str(edge.get("to") or "") if edge else ""
            direction = animate.get("direction")
            if direction not in ("forward", "reverse"):
                direction = "forward"
            if src and dst:
                flow_a, flow_b = (src, dst) if direction == "forward" else (dst, src)
                if flow_a not in highlight:
                    highlight.append(flow_a)
                if flow_b not in highlight:
                    highlight.append(flow_b)
            animate = {
                "edge": animate["edge"],
                "label": animate.get("label", "") or "",
                "direction": direction,
            }

        cleaned_steps.append({
            "narration": s.get("narration", ""),
            "highlight": highlight,
            "animate": animate,
            "citations": s.get("citations", []) or [],
        })

    return {
        "repo_id": repo_id,
        "question": request.question,
        "steps": cleaned_steps,
    }


# ── Zoom (per-component deep dive) ───────────────────────────────────────────


class ZoomRequest(BaseModel):
    component_id: str
    question: str = ""
    narration: str = ""


def _chunks_for_component(repo_id: str, component: dict, fallback_query: str) -> list[dict]:
    """Get code chunks relevant to a component.

    Primary strategy: pull chunks from the files the component lists.
    Fallback: semantic retrieval using the fallback_query when the component
    has no files or returned no chunks (e.g. external services).
    """
    collection = get_collection(repo_id)
    files = (component.get("files") or [])[:_ZOOM_FILES_CAP]
    out: list[dict] = []

    for fp in files:
        try:
            results = collection.get(
                where={"file_path": fp},
                limit=_ZOOM_FILE_CHUNK_CAP,
                include=["documents", "metadatas"],
            )
            docs = results.get("documents") or []
            metas = results.get("metadatas") or []
            for doc, meta in zip(docs, metas):
                out.append({"text": doc, "metadata": meta})
        except Exception:
            continue

    if out:
        return out

    # Fallback — semantic retrieval against the question + component label
    query = f"{component.get('label', '')} {fallback_query}".strip() or component.get("label", "")
    return _retrieve_rag_chunks(repo_id, query, k=5) if query else []


def _build_zoom_prompt(component: dict, question: str, narration: str, chunks: list[dict]) -> str:
    chunks_block = ""
    for c in chunks:
        m = c["metadata"]
        chunks_block += f"[{m.get('file_path', '')}:{m.get('start_line', 1)}]\n"
        chunks_block += f"```{m.get('language', '')}\n{c['text']}\n```\n\n"

    files_list = "\n".join(f"  - {fp}" for fp in (component.get("files") or [])) or "  (none listed)"

    return f"""You are explaining ONE specific component of a system in the context of a user's
question. Focus only on this component — do NOT re-explain the full system or
describe how other components work. Where relevant, reference the current step
of the narrative so your explanation fits the bigger flow.

COMPONENT:
  id:    {component.get("id", "")}
  label: {component.get("label", "")}
  kind:  {component.get("kind", "")}
  files listed for this component:
{files_list}

USER QUESTION: {question or "(general overview)"}
CURRENT STEP NARRATION: {narration or "(no active step)"}

CODE CONTEXT:
{chunks_block or "(no chunks available)"}

Respond with ONLY a single JSON object, no prose, no code fences:

{{
  "deep_dive": "<2-4 short paragraphs explaining this component's internals and role in the current flow. You may use `inline code`. Target ~120-220 words.>",
  "involved_files": [
    {{ "file_path": "<relative path>", "role": "<short role>", "start_line": <int>, "end_line": <int> }}
  ],
  "tools": ["<external lib or framework name>", ...],
  "citations": [
    {{ "file_path": "<path>", "start_line": <int>, "end_line": <int> }}
  ]
}}

Guidelines:
- involved_files: 1-5 files from the provided context that are core to THIS component. Each needs a short role description.
- tools: REQUIRED. 2-8 external libraries, frameworks, languages, or services that make up this component's tech stack (e.g. "FastAPI", "ChromaDB", "sentence-transformers", "Python", "D3.js"). Infer from imports, file extensions, and code patterns in the CODE CONTEXT. Only return [] if there is genuinely no code context at all.
- citations: 2-4 (file_path, start_line) pairs from the CODE CONTEXT that support the deep_dive.
- Do NOT invent files that are not in the provided context.
- Do NOT reference other components except in passing to orient the reader.

JSON:"""


@router.post("/zoom/{repo_id}")
def post_zoom(repo_id: RepoId, request: ZoomRequest):
    if not collection_exists(repo_id):
        raise HTTPException(status_code=404, detail="Repo not indexed")

    # Load the cached system doc so we can look up the component
    cache_path = _DEPS_DIR / f"{repo_id}_system.json"
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            system_doc = json.load(f)
    else:
        system_doc = _generate_system_doc(repo_id)

    component = next(
        (c for c in system_doc.get("components", []) if c.get("id") == request.component_id),
        None,
    )
    # Hierarchical mode: top-level overview only carries subsystem boxes, so
    # internal-subsystem components live in deps/{repo}_subsystems/*.json.
    # Fall through to those caches before giving up.
    if component is None and system_doc.get("hierarchical"):
        sub_dir = _subsystem_dir(repo_id)
        if sub_dir.exists():
            for path in sub_dir.glob("*.json"):
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        sub = json.load(f)
                except (OSError, json.JSONDecodeError):
                    continue
                hit = next(
                    (c for c in sub.get("components") or [] if c.get("id") == request.component_id),
                    None,
                )
                if hit is not None:
                    component = hit
                    break
    if component is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown component_id {request.component_id!r} for this repo",
        )

    # In-memory cache key — same question + component returns instantly on replay
    q_key = hashlib.md5((request.question + "||" + request.narration).encode("utf-8")).hexdigest()
    cache_key = (repo_id, request.component_id, q_key)
    if cache_key in _zoom_cache:
        return _zoom_cache[cache_key]

    chunks = _chunks_for_component(repo_id, component, fallback_query=request.question)
    prompt = _build_zoom_prompt(component, request.question, request.narration, chunks)

    llm = get_llm("zoom")
    try:
        raw = str(llm.complete(prompt))
    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail={
                "message": "Zoom model call failed.",
                "raw": str(e)[:800],
            },
        ) from e

    parsed = _parse_json_from_llm(raw)
    if not parsed:
        raise HTTPException(
            status_code=502,
            detail={
                "message": "Zoom model returned unreadable JSON.",
                "raw": raw[:800],
            },
        )
    if "deep_dive" not in parsed:
        dd = parsed.get("deep_dive_text") or parsed.get("deepDive")
        if isinstance(dd, str) and dd.strip():
            parsed["deep_dive"] = dd
    if not str(parsed.get("deep_dive", "")).strip():
        raise HTTPException(
            status_code=502,
            detail={
                "message": "Nemotron returned zoom JSON without a deep_dive field.",
                "raw": raw[:800],
            },
        )

    # Normalize & prune fields to known shape
    def _clean_file_ref(obj):
        if not isinstance(obj, dict):
            return None
        fp = obj.get("file_path")
        if not fp:
            return None
        ref = {"file_path": str(fp)}
        if "role" in obj:
            ref["role"] = str(obj.get("role") or "")
        sl = obj.get("start_line")
        try:
            ref["start_line"] = int(sl) if sl is not None else 1
        except Exception:
            ref["start_line"] = 1
        el = obj.get("end_line")
        try:
            ref["end_line"] = int(el) if el is not None else ref["start_line"]
        except Exception:
            ref["end_line"] = ref["start_line"]
        return ref

    result = {
        "repo_id": repo_id,
        "component_id": component.get("id"),
        "component_label": component.get("label"),
        "component_kind": component.get("kind"),
        "deep_dive": str(parsed.get("deep_dive", "")),
        "involved_files": [f for f in (_clean_file_ref(x) for x in (parsed.get("involved_files") or [])) if f],
        "tools": [str(t) for t in (parsed.get("tools") or []) if t],
        "citations": [f for f in (_clean_file_ref(x) for x in (parsed.get("citations") or [])) if f],
    }

    _zoom_cache[cache_key] = result
    return result


# ── Trace impact (single-file change consequence analysis) ───────────────────


_TRACE_FILE_CHUNK_CAP = 3
_TRACE_DEP_CHUNK_CAP = 1
_TRACE_DEP_FILES_CAP = 6


class TraceImpactRequest(BaseModel):
    question: str
    origin_file: str | None = None


def _load_dep_graph(repo_id: str) -> dict[str, list[str]]:
    dep_path = _DEPS_DIR / f"{repo_id}_deps.json"
    if not dep_path.exists():
        return {}
    try:
        with open(dep_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return {k: list(v) if isinstance(v, list) else [] for k, v in data.items()}
    except Exception:
        pass
    return {}


def _guess_origin_file(question: str, all_files: list[str]) -> str | None:
    q = question or ""
    if not q or not all_files:
        return None

    candidates: list[tuple[int, str]] = []
    q_lower = q.lower()
    for fp in all_files:
        if not fp:
            continue
        if fp in q:
            candidates.append((len(fp), fp))
            continue
        name = fp.split("/")[-1]
        if name and len(name) >= 3 and name in q:
            candidates.append((len(name), fp))
            continue
        if fp.lower() in q_lower:
            candidates.append((len(fp), fp))

    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def _chunks_for_file(repo_id: str, file_path: str, cap: int) -> list[dict]:
    if not file_path:
        return []
    try:
        collection = get_collection(repo_id)
        results = collection.get(
            where={"file_path": file_path},
            limit=cap,
            include=["documents", "metadatas"],
        )
        docs = results.get("documents") or []
        metas = results.get("metadatas") or []
        return [{"text": d, "metadata": m} for d, m in zip(docs, metas)]
    except Exception:
        return []


def _build_trace_prompt(
    question: str,
    origin_file: str | None,
    all_files: list[str],
    direct_dependents: list[str],
    system_doc: dict,
    origin_chunks: list[dict],
    dep_chunks: list[dict],
) -> str:
    def _fmt_chunks(chunks: list[dict]) -> str:
        out = ""
        for c in chunks:
            m = c["metadata"]
            out += f"[{m.get('file_path', '')}:{m.get('start_line', 1)}]\n"
            out += f"```{m.get('language', '')}\n{c['text']}\n```\n\n"
        return out or "(none)"

    slim_components = [
        {"id": c["id"], "label": c["label"], "kind": c["kind"], "files": c.get("files", [])[:4]}
        for c in system_doc.get("components", [])
    ]
    slim_edges = [
        {"id": e["id"], "from": e["from"], "to": e["to"], "label": e["label"]}
        for e in system_doc.get("edges", [])
    ]
    system_block = json.dumps({"components": slim_components, "edges": slim_edges}, indent=2)

    files_block = "\n".join(all_files[:300])
    direct_block = "\n".join(f"  - {fp}" for fp in direct_dependents[:40]) or "  (none — file has no static reverse deps)"

    origin_line = origin_file or "(unknown — infer the most likely target file from the question and file list)"

    return f"""You are a senior engineer performing CHANGE IMPACT ANALYSIS on a single file in
this codebase. The user wants to know how a change/action in ONE specific file
will ripple through the rest of the system. Decide which other files are
SIGNIFICANTLY affected, infer the most likely causal path from the origin file
to the most impacted target file(s), and explain the consequences.

You are the source of truth for SIGNIFICANCE. Static reverse-dependencies are
provided as a hint, but you should weigh them against the question's intent
and include files that are conceptually impacted even if the static graph
misses them. Likewise, prune static dependents that are NOT meaningfully
impacted by the user's change.

Respond with ONLY a single JSON object — no prose, no code fences:

{{
  "origin_file": "<repo-relative path of the file the user is asking about>",
  "primary_path": ["<origin_file>", "<intermediate file>", ..., "<target file>"],
  "related_files": [
    {{
      "file_path": "<repo-relative path>",
      "significance": "high" | "medium" | "low",
      "reason": "<1 short sentence describing why this file is affected>"
    }}
  ],
  "connections": [
    {{
      "from": "<repo-relative path>",
      "to": "<repo-relative path>",
      "kind": "imports" | "calls" | "data" | "event" | "config" | "schema" | "ui",
      "detail": "<short explanation of how the change in `from` propagates to `to`>"
    }}
  ],
  "summary": "<2-5 short paragraphs explaining the consequences of changing the origin file. You may use `inline code` and inline citations like [path:line]. Target ~200-350 words.>",
  "citations": [
    {{ "file_path": "<path>", "start_line": <int> }}
  ]
}}

Guidelines:
- All file paths MUST appear in the REPO FILE LIST below. Do NOT invent files.
- `primary_path` is the single most important causal chain: start at `origin_file`,
  end at the most impacted target file. 2-6 entries.
- `related_files` should list 3-12 OTHER files (excluding files already in
  `primary_path`) that the origin change touches. Rank by significance.
- `connections` describes at least every edge in `primary_path` plus the most
  important origin -> related_file links. 4-15 entries total.
- Inline citations in `summary` use the form [path:line] and MUST refer to
  files in the provided context.

USER QUESTION: {question}

CANDIDATE ORIGIN FILE (heuristic guess — confirm or override): {origin_line}

REPO FILE LIST (truncated to 300):
{files_block}

STATIC REVERSE DEPENDENTS OF ORIGIN (files that import the origin file):
{direct_block}

SYSTEM ARCHITECTURE (logical components & edges):
{system_block}

ORIGIN FILE CODE CONTEXT:
{_fmt_chunks(origin_chunks)}

DEPENDENT FILES CODE CONTEXT:
{_fmt_chunks(dep_chunks)}

JSON:"""


@router.post("/trace_impact/{repo_id}")
def post_trace_impact(repo_id: RepoId, request: TraceImpactRequest):
    if not collection_exists(repo_id):
        raise HTTPException(status_code=404, detail="Repo not indexed")

    files_path = _DEPS_DIR / f"{repo_id}_files.json"
    if not files_path.exists():
        raise HTTPException(status_code=404, detail="File list missing — re-index repo")
    with open(files_path, "r", encoding="utf-8") as f:
        all_files = json.load(f)
    file_set = set(all_files)

    system_cache = _DEPS_DIR / f"{repo_id}_system.json"
    if system_cache.exists():
        with open(system_cache, "r", encoding="utf-8") as f:
            system_doc = json.load(f)
    else:
        system_doc = _generate_system_doc(repo_id)

    dep_graph = _load_dep_graph(repo_id)

    origin_file = (request.origin_file or "").strip().lstrip("/") or None
    if origin_file and origin_file not in file_set:
        origin_file = None
    if not origin_file:
        origin_file = _guess_origin_file(request.question, all_files)

    trace_key = (
        repo_id,
        origin_file or "",
        hashlib.md5((request.question or "").encode("utf-8")).hexdigest(),
    )
    if trace_key in _trace_cache:
        return _trace_cache[trace_key]

    direct_dependents: list[str] = []
    if origin_file and origin_file in dep_graph:
        direct_dependents = [d for d in dep_graph[origin_file] if d in file_set]

    origin_chunks = _chunks_for_file(repo_id, origin_file, _TRACE_FILE_CHUNK_CAP) if origin_file else []
    dep_chunks: list[dict] = []
    for fp in direct_dependents[:_TRACE_DEP_FILES_CAP]:
        dep_chunks.extend(_chunks_for_file(repo_id, fp, _TRACE_DEP_CHUNK_CAP))

    if not origin_chunks and not dep_chunks:
        origin_chunks = _retrieve_rag_chunks(repo_id, request.question, k=6)

    prompt = _build_trace_prompt(
        question=request.question,
        origin_file=origin_file,
        all_files=all_files,
        direct_dependents=direct_dependents,
        system_doc=system_doc,
        origin_chunks=origin_chunks,
        dep_chunks=dep_chunks,
    )

    llm = get_llm("trace")
    raw = str(llm.complete(prompt))

    parsed = _parse_json_from_llm(raw)
    if not parsed or not isinstance(parsed, dict):
        raise HTTPException(
            status_code=502,
            detail={
                "message": "Nemotron returned invalid trace JSON.",
                "raw": raw[:800],
            },
        )

    def _norm_path(p) -> str | None:
        if not isinstance(p, str):
            return None
        p = p.strip().lstrip("/")
        return p if p in file_set else None

    out_origin = _norm_path(parsed.get("origin_file")) or origin_file

    primary_in = parsed.get("primary_path") or []
    primary_path: list[str] = []
    seen_p: set[str] = set()
    for entry in primary_in:
        fp = _norm_path(entry)
        if fp and fp not in seen_p:
            seen_p.add(fp)
            primary_path.append(fp)
    if out_origin and (not primary_path or primary_path[0] != out_origin):
        primary_path = [out_origin] + [p for p in primary_path if p != out_origin]

    primary_set = set(primary_path)

    related_in = parsed.get("related_files") or []
    related_files: list[dict] = []
    seen_r: set[str] = set()
    for r in related_in:
        if not isinstance(r, dict):
            continue
        fp = _norm_path(r.get("file_path"))
        if not fp or fp in primary_set or fp in seen_r:
            continue
        sig = str(r.get("significance") or "medium").lower()
        if sig not in ("high", "medium", "low"):
            sig = "medium"
        related_files.append({
            "file_path": fp,
            "significance": sig,
            "reason": str(r.get("reason") or "")[:400],
        })
        seen_r.add(fp)

    sig_order = {"high": 0, "medium": 1, "low": 2}
    related_files.sort(key=lambda x: sig_order.get(x["significance"], 1))

    connections_in = parsed.get("connections") or []
    connections: list[dict] = []
    valid_kinds = {"imports", "calls", "data", "event", "config", "schema", "ui"}
    for c in connections_in:
        if not isinstance(c, dict):
            continue
        a = _norm_path(c.get("from"))
        b = _norm_path(c.get("to"))
        if not a or not b or a == b:
            continue
        kind = str(c.get("kind") or "calls").lower()
        if kind not in valid_kinds:
            kind = "calls"
        connections.append({
            "from": a,
            "to": b,
            "kind": kind,
            "detail": str(c.get("detail") or "")[:400],
        })

    def _clean_cite(obj):
        if not isinstance(obj, dict):
            return None
        fp = obj.get("file_path")
        if not isinstance(fp, str) or not fp.strip():
            return None
        ref = {"file_path": fp.strip().lstrip("/")}
        sl = obj.get("start_line")
        try:
            ref["start_line"] = int(sl) if sl is not None else 1
        except Exception:
            ref["start_line"] = 1
        return ref

    citations = [c for c in (_clean_cite(x) for x in (parsed.get("citations") or [])) if c]

    result = {
        "repo_id": repo_id,
        "question": request.question,
        "origin_file": out_origin,
        "primary_path": primary_path,
        "related_files": related_files,
        "connections": connections,
        "summary": str(parsed.get("summary") or ""),
        "citations": citations,
    }
    _trace_cache[trace_key] = result
    return result
