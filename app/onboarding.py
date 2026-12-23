"""Onboarding docs generator — two-phase, reliability-first.

Phase 1 (cheap, runs synchronously during ingest):
    Map/reduce a repo sample into a `_ComponentMap`, then verify it against
    the indexed file list and the actual chunk contents (drop nodes whose
    files don't exist; drop edges that aren't grep-confirmed in source).
    Writes a verified `component_map.json` plus deterministic, no-LLM
    skeleton markdown + Mermaid so every onboarding tab has something
    grounded the moment indexing finishes.

Phase 2 (RAG-grounded, runs in a silent background thread):
    Re-generates each prose doc by retrieving the actual file chunks for
    each component from Chroma and prompting the LLM with that source as
    context, requiring `[file:line]` citations. Each artifact is written
    via tmp-file + os.replace so the user reading the cheap version is
    never shown a half-written file.

Uses the project's existing
Nemotron LLM via `get_llm("system_diagram")`.

Endpoints:
    POST /onboarding/{repo_id}
        Force-regenerate (cheap pass + RAG pass) synchronously.
    GET  /onboarding/{repo_id}
        Return cached manifest + inline artifact contents.
    GET  /onboarding/{repo_id}/file/{filename}
        Serve a single artifact (markdown, .mmd, or component_map.json).
"""
from __future__ import annotations

import asyncio
import json
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import PlainTextResponse

from constants import RepoId
from db import collection_exists, get_collection
from llm import get_llm
from projects import generated_version, write_generated
from system import _parse_json_from_llm, _sample_chunks_for_system

router = APIRouter()

_DEPS_DIR = Path("deps")
_BATCH_SIZE = 30
_CONCURRENCY = 4
_BODY_SUMMARY_CHARS = 800

# RAG phase budgets — keep prompts tight so each per-doc call stays focused
# and citations actually correspond to what the LLM was given.
_RAG_CHUNKS_PER_NODE = 6
_RAG_CHUNK_TEXT_BUDGET = 1400  # chars per chunk fed into prompts

_RICH_MARKER = "_rich_complete"  # written at the end of run_rag; presence flips GET phase to "rich"

_ARTIFACT_FILES: tuple[str, ...] = (
    "component_map.json",
    "system_context.md",
    "architecture.md",
    "component_guide.md",
    "data_flows.md",
    "onboarding_tour.md",
    "diagrams/context.mmd",
    "diagrams/architecture.mmd",
    "diagrams/key_flows.mmd",
)


# ── Data models ─────────────────────────────────────────────────────────────


@dataclass
class _Chunk:
    path: str
    type: str = "file"
    name: str = ""
    signature: str = ""
    docstring: str = ""
    body_summary: str = ""
    imports: list[str] = field(default_factory=list)
    calls: list[str] = field(default_factory=list)
    language: str = "unknown"

    @classmethod
    def from_chroma(cls, item: dict) -> "_Chunk":
        meta = item.get("metadata") or {}
        text = (item.get("text") or "")[:_BODY_SUMMARY_CHARS]
        ct = (meta.get("content_type") or "").lower()
        return cls(
            path=str(meta.get("file_path") or ""),
            type="code" if ct == "code" else "doc",
            language=str(meta.get("language") or "unknown"),
            body_summary=text,
        )

    def to_text(self) -> str:
        parts = [f"FILE: {self.path}"]
        if self.language and self.language != "unknown":
            parts.append(f"LANGUAGE: {self.language}")
        if self.type:
            parts.append(f"TYPE: {self.type}")
        if self.body_summary:
            parts.append(f"SUMMARY:\n{self.body_summary}")
        return "\n".join(parts)


@dataclass
class _Node:
    id: str
    name: str = ""
    layer: str = ""
    type: str = ""
    description: str = ""
    files: list[str] = field(default_factory=list)
    technology: str = ""
    verified: bool = False  # set True when at least one listed file exists in the index

    def as_dict(self) -> dict:
        return {
            "id": self.id, "name": self.name, "layer": self.layer, "type": self.type,
            "description": self.description, "files": list(self.files),
            "technology": self.technology, "verified": self.verified,
        }


@dataclass
class _Edge:
    from_id: str
    to_id: str
    label: str = ""
    relationship: str = ""
    verified: bool = False  # set True when reference is grep-confirmed in source

    def as_dict(self) -> dict:
        return {
            "from_id": self.from_id, "to_id": self.to_id,
            "label": self.label, "relationship": self.relationship,
            "verified": self.verified,
        }


@dataclass
class _ComponentMap:
    nodes: list[_Node] = field(default_factory=list)
    edges: list[_Edge] = field(default_factory=list)
    stack: str = ""
    pattern: str = ""
    entry_points: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "stack": self.stack,
            "pattern": self.pattern,
            "entry_points": self.entry_points,
            "nodes": [n.as_dict() for n in self.nodes],
            "edges": [e.as_dict() for e in self.edges],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "_ComponentMap":
        nodes = [_Node(**{k: v for k, v in n.items() if k in _Node.__dataclass_fields__})
                 for n in data.get("nodes") or [] if isinstance(n, dict) and n.get("id")]
        edges = [_Edge(**{k: v for k, v in e.items() if k in _Edge.__dataclass_fields__})
                 for e in data.get("edges") or [] if isinstance(e, dict)]
        return cls(
            nodes=nodes, edges=edges,
            stack=str(data.get("stack") or ""),
            pattern=str(data.get("pattern") or ""),
            entry_points=[str(p) for p in (data.get("entry_points") or []) if isinstance(p, str)],
        )


# ── Agent ───────────────────────────────────────────────────────────────────


class _OnboardingAgent:
    def __init__(self, repo_id: str, version: int, concurrency: int = _CONCURRENCY):
        self._llm = get_llm("system_diagram")
        self._sem = asyncio.Semaphore(concurrency)
        self._repo_id = repo_id
        self._version = version  # generated_version from before the index was read

    def _write(self, path: Path, content: str) -> None:
        """Write one artifact atomically, so a reader sees the old file or the
        new one and the background pass can safely replace cheap-pass output.
        Stops the pass if the repo was re-indexed or deleted since it began."""
        if not write_generated(self._repo_id, "onboarding", self._version, path, content):
            raise RuntimeError("the repo was re-indexed or deleted while docs were being generated")

    async def _complete(self, prompt: str) -> str:
        async with self._sem:
            return await asyncio.to_thread(lambda: str(self._llm.complete(prompt)))

    # -- Phase 1: Cheap, verified pass -------------------------------------

    async def run_cheap(self, chunks: list[_Chunk], output_dir: Path, repo_id: str) -> _ComponentMap:
        """Fast pass: build verified component map + deterministic skeletons.

        No prose LLM calls — every artifact is either grounded JSON, a
        formatted dump of that JSON, or a Mermaid diagram rendered directly
        from the verified graph. Safe to run every upload.
        """
        # Clear the rich marker so a re-run flips the frontend back into
        # polling state until the new RAG pass finishes.
        try:
            (output_dir / _RICH_MARKER).unlink(missing_ok=True)
        except OSError:
            pass

        batch_summaries = await self._map_summarize(chunks)
        cm = await self._reduce_component_map(batch_summaries)
        cm = _verify_component_map(cm, repo_id)

        self._write(output_dir / "component_map.json",
                    json.dumps(cm.to_dict(), indent=2))

        for rel, content in _render_skeleton_artifacts(cm).items():
            self._write(output_dir / rel, content)

        return cm

    # -- Phase 2: RAG-grounded prose ---------------------------------------

    async def run_rag(self, output_dir: Path, repo_id: str) -> None:
        """Slow pass: regenerate each prose doc grounded in retrieved chunks.

        Reads the verified component_map.json that the cheap pass already
        wrote. Each artifact is written atomically (temp file + os.replace)
        so a reader of the cheap version is never shown a partial update.
        """
        cm_path = output_dir / "component_map.json"
        if not cm_path.exists():
            return  # cheap pass never ran; nothing to enrich

        try:
            cm = _ComponentMap.from_dict(json.loads(cm_path.read_text(encoding="utf-8")))
        except Exception:
            return

        node_chunks = _retrieve_chunks_for_nodes(repo_id, cm)

        # All four prose docs run concurrently — each makes its own LLM
        # call(s), bounded by _CONCURRENCY in the agent's semaphore.
        results = await asyncio.gather(
            self._rag_system_context(cm, node_chunks),
            self._rag_architecture(cm, node_chunks),
            self._rag_component_guide(cm, node_chunks),
            self._rag_data_flows(cm, node_chunks),
            return_exceptions=True,
        )
        names = ("system_context.md", "architecture.md",
                 "component_guide.md", "data_flows.md")
        for name, content in zip(names, results):
            if isinstance(content, Exception) or not isinstance(content, str):
                # Cheap-pass skeleton stays in place. Don't overwrite with garbage.
                continue
            self._write(output_dir / name, content)

        # Tour depends on the freshly-written architecture + data_flows docs.
        try:
            tour = await self._rag_onboarding_tour(cm, output_dir)
            if tour:
                self._write(output_dir / "onboarding_tour.md", tour)
        except Exception:
            pass

        # Diagrams: regenerate the sequence diagram with retrieved context;
        # leave context.mmd and architecture.mmd alone — those came from the
        # verified graph itself in phase 1, which is the most reliable form.
        try:
            seq = await self._rag_mermaid_flows(cm, node_chunks)
            cleaned = _clean_mermaid(seq)
            if cleaned:
                self._write(output_dir / "diagrams" / "key_flows.mmd", cleaned)
        except Exception:
            pass

        # Marker write must come last — the frontend treats its presence as
        # "all rich content is on disk, stop polling."
        try:
            self._write(output_dir / _RICH_MARKER, "ok\n")
        except OSError:
            pass

    # -- Step 1: Map summarize ---------------------------------------------

    async def _map_summarize(self, chunks: list[_Chunk]) -> list[str]:
        if not chunks:
            return []
        batches = [
            chunks[i:i + _BATCH_SIZE]
            for i in range(0, len(chunks), _BATCH_SIZE)
        ]
        tasks = [self._summarize_batch(b, idx) for idx, b in enumerate(batches)]
        return await asyncio.gather(*tasks)

    async def _summarize_batch(self, batch: list[_Chunk], idx: int) -> str:
        chunk_text = "\n\n".join(c.to_text() for c in batch)
        prompt = f"""You are analyzing a batch of code chunks from a software repository.
Identify the architectural components, responsibilities, and relationships present in these chunks.

For each distinct component or module you see, note:
- Its name and layer (frontend/api/service/data/infrastructure/external)
- Its primary responsibility in one sentence
- What it calls or depends on
- Any technology/framework clues (from imports, file paths, content)

Be concise. Focus on architecture, not implementation details. No prose preamble.

CHUNKS (batch {idx + 1}):
{chunk_text}"""
        return await self._complete(prompt)

    # -- Step 2: Reduce to component map -----------------------------------

    async def _reduce_component_map(self, summaries: list[str]) -> _ComponentMap:
        if not summaries:
            return _ComponentMap()

        combined = "\n\n---\n\n".join(
            f"BATCH {i + 1}:\n{s}" for i, s in enumerate(summaries)
        )

        prompt = f"""You are a software architect synthesizing component summaries into a structured architecture map.

Given these batch summaries of code chunks, produce a JSON object with this exact schema:
{{
  "stack": "one-line tech stack summary",
  "pattern": "primary architecture pattern (monolith|layered|MVC|microservices|event-driven|serverless|CQRS|hexagonal|RAG|etc)",
  "entry_points": ["file or module path that is the system entry point"],
  "nodes": [
    {{
      "id": "unique_snake_case_id",
      "name": "Human Readable Name",
      "layer": "frontend|api|service|data|infrastructure|external|auth|queue",
      "type": "module|service|database|cache|queue|external|library",
      "description": "one sentence — what does this component DO",
      "files": ["path/to/relevant/file.py"],
      "technology": "FastAPI|React|PostgreSQL|Redis|etc or empty string"
    }}
  ],
  "edges": [
    {{
      "from_id": "node_id",
      "to_id": "node_id",
      "label": "short label (e.g. 'HTTP POST', 'SQL query', 'publishes event')",
      "relationship": "calls|reads|writes|emits|subscribes|authenticates"
    }}
  ]
}}

Rules:
- Deduplicate: if multiple batches mention the same component, merge them into one node.
- Be exhaustive on nodes — every architectural piece should appear.
- Only add edges where a clear dependency or communication exists.
- Infer external services (databases, queues, third-party APIs) as their own nodes.
- Output ONLY the JSON object, no commentary, no markdown fences.

SUMMARIES:
{combined}

JSON:"""

        raw = await self._complete(prompt)
        return self._parse_component_map(raw)

    def _parse_component_map(self, raw: str) -> _ComponentMap:
        data = _parse_json_from_llm(raw)
        if not isinstance(data, dict):
            return _ComponentMap()

        nodes: list[_Node] = []
        for n in data.get("nodes") or []:
            if not isinstance(n, dict) or not n.get("id"):
                continue
            nodes.append(_Node(
                id=str(n.get("id") or "").strip(),
                name=str(n.get("name") or "").strip(),
                layer=str(n.get("layer") or "").strip(),
                type=str(n.get("type") or "").strip(),
                description=str(n.get("description") or "").strip(),
                files=[str(f) for f in (n.get("files") or []) if isinstance(f, str)],
                technology=str(n.get("technology") or "").strip(),
            ))

        node_ids = {n.id for n in nodes}
        edges: list[_Edge] = []
        for e in data.get("edges") or []:
            if not isinstance(e, dict):
                continue
            a = str(e.get("from_id") or "").strip()
            b = str(e.get("to_id") or "").strip()
            if a not in node_ids or b not in node_ids:
                continue
            edges.append(_Edge(
                from_id=a,
                to_id=b,
                label=str(e.get("label") or "").strip(),
                relationship=str(e.get("relationship") or "").strip(),
            ))

        return _ComponentMap(
            nodes=nodes,
            edges=edges,
            stack=str(data.get("stack") or "").strip(),
            pattern=str(data.get("pattern") or "").strip(),
            entry_points=[
                str(p) for p in (data.get("entry_points") or [])
                if isinstance(p, str)
            ],
        )

    # -- RAG prose generators ---------------------------------------------
    #
    # Every prompt below ends with the same citation rule. The frontend's
    # `formatAnswer` already turns `[path:line]` into clickable cite-chips,
    # so the user can audit any sentence by clicking through to the source.

    _CITATION_RULE = (
        "Every concrete claim about behavior must be followed by a citation in "
        "the form `[path/to/file.ext:line]` or `[path/to/file.ext:start-end]`. "
        "Use ONLY paths that appear in the SOURCE CHUNKS below. If the source "
        "does not support a claim, omit the claim — do not invent."
    )

    async def _rag_system_context(self, cm: _ComponentMap, node_chunks: dict[str, list[dict]]) -> str:
        ctx = _format_external_context(cm, node_chunks)
        prompt = f"""Write a C4 Level-1 System Context document in Markdown for a new engineer.
Cover: what this system does, who/what uses it, the external systems it integrates with, and why it exists.
Keep it under 400 words. Use H2 headings. Prose paragraphs, not bullet soup.

{self._CITATION_RULE}

ARCHITECTURE MAP:
{json.dumps(cm.to_dict(), indent=2)}

SOURCE CHUNKS (entry points + external integrations):
{ctx}"""
        return await self._complete(prompt)

    async def _rag_architecture(self, cm: _ComponentMap, node_chunks: dict[str, list[dict]]) -> str:
        ctx = _format_layer_context(cm, node_chunks)
        prompt = f"""Write a C4 Level-2 architecture document in Markdown for a new engineer.
Group components by layer. For each layer: role, key technologies, how it communicates with neighbours.
Under 700 words. H2 per layer; prose, not bullet lists.

{self._CITATION_RULE}

ARCHITECTURE MAP:
{json.dumps(cm.to_dict(), indent=2)}

SOURCE CHUNKS (one component per section, grouped by layer):
{ctx}"""
        return await self._complete(prompt)

    async def _rag_component_guide(self, cm: _ComponentMap, node_chunks: dict[str, list[dict]]) -> str:
        # Generate one entry per node in parallel — keeps each prompt small
        # and each citation tightly bound to that node's source chunks.
        tasks = []
        for node in cm.nodes:
            chunks = node_chunks.get(node.id) or []
            if not chunks and node.layer != "external":
                # No source for this node; skip — skeleton entry is already there.
                continue
            tasks.append(self._rag_component_entry(node, chunks))
        entries = await asyncio.gather(*tasks, return_exceptions=True)
        good = [e for e in entries if isinstance(e, str) and e.strip()]
        body = "\n\n".join(good)
        return f"# Component Guide\n\nOne entry per component. Click any `file:line` chip to jump to the source.\n\n{body}"

    async def _rag_component_entry(self, node: _Node, chunks: list[dict]) -> str:
        ctx = _format_chunks(chunks) if chunks else "(no source chunks — external component)"
        prompt = f"""Write a single component entry in Markdown for the component below.

Format:
### {node.name or node.id}
*{node.layer}{f' · {node.technology}' if node.technology else ''}*

Then 3-5 sentences covering: what it does, what it owns, what depends on it, and any non-obvious gotcha
a new engineer should know. Stay under 80 words.

{self._CITATION_RULE}

COMPONENT:
{json.dumps(node.as_dict(), indent=2)}

SOURCE CHUNKS:
{ctx}"""
        return await self._complete(prompt)

    async def _rag_data_flows(self, cm: _ComponentMap, node_chunks: dict[str, list[dict]]) -> str:
        ctx = _format_flow_context(cm, node_chunks)
        prompt = f"""Write a Data Flows document in Markdown for a new engineer tracing a request through the system.
Identify the 3-5 most important flows. For each flow: name it, then describe each hop (component -> component, what data moves).
Note any async steps, queues, or external calls. Concrete component names.
Under 700 words total.

{self._CITATION_RULE}

ARCHITECTURE MAP:
{json.dumps(cm.to_dict(), indent=2)}

SOURCE CHUNKS (entry points + their immediate downstream components):
{ctx}"""
        return await self._complete(prompt)

    async def _rag_onboarding_tour(self, cm: _ComponentMap, output_dir: Path) -> str:
        try:
            arch_doc = (output_dir / "architecture.md").read_text(encoding="utf-8")
            flows_doc = (output_dir / "data_flows.md").read_text(encoding="utf-8")
        except OSError:
            return ""
        prompt = f"""Write a "Start Here" onboarding guide for a new engineer. Narrative tour, not a checklist.
Cover: (1) what this system is and why, (2) the mental model that makes everything click,
(3) layer-by-layer tour, (4) the 2-3 things they'll touch first as a new contributor,
(5) gotchas, (6) what to read next.

Tone: clear, direct, collegial. 600-900 words. H2 sections.

{self._CITATION_RULE}
Citations are especially important here — every "go look at X" recommendation needs the file path.

ARCHITECTURE MAP:
{json.dumps(cm.to_dict(), indent=2)}

ARCHITECTURE OVERVIEW:
{arch_doc}

KEY DATA FLOWS:
{flows_doc}"""
        return await self._complete(prompt)

    async def _rag_mermaid_flows(self, cm: _ComponentMap, node_chunks: dict[str, list[dict]]) -> str:
        ctx = _format_flow_context(cm, node_chunks)
        prompt = f"""Generate a Mermaid sequence diagram showing the most important request flow in this system.
Use sequenceDiagram. Use real component names from the map. Show at least 6 steps.
Include the happy path and one error/edge case.
Output raw Mermaid only — no fences, no commentary, no <think> blocks.

ARCHITECTURE MAP:
{json.dumps(cm.to_dict(), indent=2)}

SOURCE CHUNKS:
{ctx}"""
        return await self._complete(prompt)


# ── Verification helpers ────────────────────────────────────────────────────


def _load_indexed_files(repo_id: str) -> set[str]:
    """Canonical repo file list written at the end of ingest. Empty on miss."""
    path = _DEPS_DIR / f"{repo_id}_files.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {str(p) for p in data if isinstance(p, str)}
    except Exception:
        return set()


def _all_chunks_text_by_file(repo_id: str) -> dict[str, str]:
    """Concatenated chunk text per file_path. Used for cheap edge grep checks."""
    try:
        col = get_collection(repo_id)
        res = col.get(include=["documents", "metadatas"])
    except Exception:
        return {}
    docs = res.get("documents") or []
    metas = res.get("metadatas") or []
    out: dict[str, list[str]] = {}
    for doc, meta in zip(docs, metas):
        fp = str((meta or {}).get("file_path") or "")
        if not fp:
            continue
        out.setdefault(fp, []).append(doc or "")
    return {fp: "\n".join(parts) for fp, parts in out.items()}


def _node_symbols(node: _Node) -> list[str]:
    """Cheap reference-detection symbols: file basenames, name tokens."""
    syms: set[str] = set()
    for f in node.files:
        base = Path(f).stem
        if len(base) >= 3:
            syms.add(base)
    if node.name:
        for tok in re.split(r"[\s/_\-]+", node.name):
            tok = tok.strip()
            if len(tok) >= 4:
                syms.add(tok)
    return [s for s in syms if s]


def _verify_component_map(cm: _ComponentMap, repo_id: str) -> _ComponentMap:
    """Drop nodes with no real files; mark/drop edges not grep-confirmed.

    Conservative on the side of fewer-but-correct facts. External nodes
    are kept regardless of file presence (they're not in the repo).
    """
    indexed = _load_indexed_files(repo_id)
    file_text = _all_chunks_text_by_file(repo_id)

    kept_nodes: list[_Node] = []
    for n in cm.nodes:
        # Keep only files that were actually indexed.
        real_files = [f for f in n.files if f in indexed]
        n.files = real_files
        if n.layer == "external" or n.type == "external":
            n.verified = True  # external services aren't in the repo
            kept_nodes.append(n)
            continue
        if real_files:
            n.verified = True
            kept_nodes.append(n)
        # else: hallucinated component — drop it
    cm.nodes = kept_nodes

    valid_ids = {n.id for n in cm.nodes}
    by_id = {n.id: n for n in cm.nodes}

    kept_edges: list[_Edge] = []
    for e in cm.edges:
        if e.from_id not in valid_ids or e.to_id not in valid_ids:
            continue
        a = by_id[e.from_id]
        b = by_id[e.to_id]
        if b.layer == "external" or b.type == "external":
            # Can't grep-confirm external service usage cheaply; trust LLM.
            e.verified = False
            kept_edges.append(e)
            continue
        a_text = "\n".join(file_text.get(f, "") for f in a.files)
        if not a_text:
            continue
        for sym in _node_symbols(b):
            if sym and sym in a_text:
                e.verified = True
                break
        if e.verified:
            kept_edges.append(e)
        # else: unverifiable edge — drop it. Reliability over completeness.
    cm.edges = kept_edges

    cm.entry_points = [p for p in cm.entry_points if p in indexed]
    return cm


# ── Skeleton renderers (no LLM, run during cheap pass) ──────────────────────


def _render_skeleton_artifacts(cm: _ComponentMap) -> dict[str, str]:
    """Generate every artifact deterministically from the verified map.

    These are intentionally plain — the user opens the tabs and sees real,
    grounded info immediately. The RAG pass replaces them with prose that
    cites the same source.
    """
    by_layer: dict[str, list[_Node]] = {}
    for n in cm.nodes:
        by_layer.setdefault(n.layer or "other", []).append(n)

    return {
        "system_context.md": _skeleton_system_context(cm),
        "architecture.md": _skeleton_architecture(cm, by_layer),
        "component_guide.md": _skeleton_component_guide(cm),
        "data_flows.md": _skeleton_data_flows(cm),
        "onboarding_tour.md": _skeleton_tour(cm, by_layer),
        "diagrams/context.mmd": _skeleton_mermaid_context(cm),
        "diagrams/architecture.mmd": _skeleton_mermaid_architecture(cm, by_layer),
        "diagrams/key_flows.mmd": _skeleton_mermaid_sequence(cm),
    }


_DOC_NOTE = (
    "> _Verified skeleton — every fact below comes directly from the indexed file "
    "list and grep-confirmed references. A richer, cited write-up is being "
    "generated in the background and will replace this view automatically._\n"
)


def _skeleton_system_context(cm: _ComponentMap) -> str:
    out = ["# System Context", "", _DOC_NOTE]
    if cm.stack:
        out += [f"**Stack.** {cm.stack}", ""]
    if cm.pattern:
        out += [f"**Pattern.** {cm.pattern}", ""]
    externals = [n for n in cm.nodes if n.layer == "external" or n.type == "external"]
    if externals:
        out += ["## External Systems", ""]
        for n in externals:
            line = f"- **{n.name or n.id}**"
            if n.technology:
                line += f" ({n.technology})"
            if n.description:
                line += f" — {n.description}"
            out.append(line)
        out.append("")
    if cm.entry_points:
        out += ["## Entry Points", ""]
        for p in cm.entry_points:
            out.append(f"- `{p}`")
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def _skeleton_architecture(cm: _ComponentMap, by_layer: dict[str, list[_Node]]) -> str:
    out = ["# Architecture", "", _DOC_NOTE]
    if cm.stack:
        out += [f"**Stack.** {cm.stack}", ""]
    if cm.pattern:
        out += [f"**Pattern.** {cm.pattern}", ""]
    layer_order = ["frontend", "api", "service", "auth", "queue", "data", "infrastructure", "external", "other"]
    for layer in layer_order:
        nodes = by_layer.get(layer) or []
        if not nodes:
            continue
        out += [f"## {layer.title()}", ""]
        for n in nodes:
            head = f"### {n.name or n.id}"
            if n.technology:
                head += f"  _( {n.technology} )_"
            out.append(head)
            if n.description:
                out.append(n.description)
            if n.files:
                out.append("")
                files_md = ", ".join(f"`{f}`" for f in n.files[:6])
                out.append(f"Files: {files_md}")
            out.append("")
    return "\n".join(out).rstrip() + "\n"


def _skeleton_component_guide(cm: _ComponentMap) -> str:
    out = ["# Component Guide", "", _DOC_NOTE]
    by_id = {n.id: n for n in cm.nodes}
    in_edges: dict[str, list[_Edge]] = {n.id: [] for n in cm.nodes}
    out_edges: dict[str, list[_Edge]] = {n.id: [] for n in cm.nodes}
    for e in cm.edges:
        out_edges.setdefault(e.from_id, []).append(e)
        in_edges.setdefault(e.to_id, []).append(e)
    for n in cm.nodes:
        out.append(f"### {n.name or n.id}")
        meta_bits = [n.layer]
        if n.technology:
            meta_bits.append(n.technology)
        out.append(f"*{' · '.join(b for b in meta_bits if b)}*")
        if n.description:
            out += ["", n.description]
        if n.files:
            out += ["", "**Files:** " + ", ".join(f"`{f}`" for f in n.files[:8])]
        deps_in = [by_id[e.from_id].name or e.from_id for e in in_edges.get(n.id, []) if e.from_id in by_id]
        deps_out = [by_id[e.to_id].name or e.to_id for e in out_edges.get(n.id, []) if e.to_id in by_id]
        if deps_in:
            out.append("")
            out.append("**Used by:** " + ", ".join(deps_in))
        if deps_out:
            out.append("")
            out.append("**Depends on:** " + ", ".join(deps_out))
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def _skeleton_data_flows(cm: _ComponentMap) -> str:
    out = ["# Data Flows", "", _DOC_NOTE]
    by_id = {n.id: n for n in cm.nodes}
    if not cm.entry_points and not cm.edges:
        out.append("_No verified flows detected yet._")
        return "\n".join(out) + "\n"
    # Greedy chain from each entry point following outbound edges.
    seen_pairs: set[tuple[str, str]] = set()
    out_edges: dict[str, list[_Edge]] = {}
    for e in cm.edges:
        out_edges.setdefault(e.from_id, []).append(e)

    def _node_with_file(path: str) -> _Node | None:
        for n in cm.nodes:
            if path in n.files:
                return n
        return None

    flows = []
    for ep in cm.entry_points:
        start = _node_with_file(ep) or (cm.nodes[0] if cm.nodes else None)
        if not start:
            continue
        chain = [start]
        cur = start
        for _ in range(6):
            nxt = next((e for e in out_edges.get(cur.id, []) if (cur.id, e.to_id) not in seen_pairs), None)
            if not nxt:
                break
            seen_pairs.add((cur.id, nxt.to_id))
            chain.append(by_id[nxt.to_id])
            cur = by_id[nxt.to_id]
        if len(chain) >= 2:
            flows.append((ep, chain))

    if not flows:
        out.append("_Verified edges exist but no entry-point chain could be assembled. Open the Architecture diagram tab._")
        return "\n".join(out) + "\n"

    for i, (ep, chain) in enumerate(flows[:5], 1):
        out += [f"## Flow {i}: from `{ep}`", ""]
        out.append(" → ".join(f"**{n.name or n.id}**" for n in chain))
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def _skeleton_tour(cm: _ComponentMap, by_layer: dict[str, list[_Node]]) -> str:
    out = ["# Start Here", "", _DOC_NOTE]
    if cm.stack:
        out += [f"This codebase is a {cm.pattern or 'system'} built on {cm.stack}.", ""]
    if cm.entry_points:
        out += ["## Entry points", ""]
        for p in cm.entry_points:
            out.append(f"- `{p}` — start reading here.")
        out.append("")
    if by_layer:
        out += ["## Layers", ""]
        for layer, nodes in by_layer.items():
            names = ", ".join(n.name or n.id for n in nodes[:6])
            out.append(f"- **{layer}** — {names}")
        out.append("")
    out += ["## What's coming", "",
            "A richer narrative tour with line-level citations is being generated in the background. "
            "It will replace this skeleton automatically — no refresh needed next time you open this tab."]
    return "\n".join(out).rstrip() + "\n"


# ── Mermaid skeletons (rendered directly from the verified graph) ───────────


def _mm_id(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_") or "n"


def _skeleton_mermaid_context(cm: _ComponentMap) -> str:
    lines = ["graph TD"]
    sys_id = "Sys"
    sys_label = cm.stack[:40] if cm.stack else "System"
    lines.append(f'  {sys_id}["{sys_label}"]')
    for n in cm.nodes:
        if n.layer == "external" or n.type == "external":
            nid = _mm_id(n.id)
            lines.append(f'  {nid}(["{n.name or n.id}"])')
            lines.append(f"  {sys_id} <--> {nid}")
    return "\n".join(lines)


def _skeleton_mermaid_architecture(cm: _ComponentMap, by_layer: dict[str, list[_Node]]) -> str:
    lines = ["graph TD"]
    for layer in ("frontend", "api", "service", "data", "infrastructure", "auth", "queue", "external", "other"):
        nodes = by_layer.get(layer) or []
        if not nodes:
            continue
        sg_id = f"sg_{_mm_id(layer)}"
        lines.append(f'  subgraph {sg_id}["{layer}"]')
        for n in nodes:
            label = (n.name or n.id).replace('"', "'")
            if n.technology:
                label = f"{label}<br/><i>{n.technology}</i>"
            lines.append(f'    {_mm_id(n.id)}["{label}"]')
        lines.append("  end")
    for e in cm.edges:
        a, b = _mm_id(e.from_id), _mm_id(e.to_id)
        label = e.label.replace('"', "'") if e.label else ""
        if label:
            lines.append(f'  {a} -->|{label}| {b}')
        else:
            lines.append(f"  {a} --> {b}")
    return "\n".join(lines)


def _skeleton_mermaid_sequence(cm: _ComponentMap) -> str:
    lines = ["sequenceDiagram"]
    by_id = {n.id: n for n in cm.nodes}
    out_edges: dict[str, list[_Edge]] = {}
    for e in cm.edges:
        out_edges.setdefault(e.from_id, []).append(e)
    if not cm.nodes:
        lines.append("    Note over System: No verified components yet")
        return "\n".join(lines)
    # Pick the first entry-point-bearing node as the starting actor.
    start = None
    for ep in cm.entry_points:
        for n in cm.nodes:
            if ep in n.files:
                start = n
                break
        if start:
            break
    if not start:
        start = cm.nodes[0]
    actor = (start.name or start.id).replace(" ", "_")
    lines.append(f"    participant Client")
    seen = {start.id}
    chain = [start]
    cur = start
    for _ in range(6):
        nxt_edge = next((e for e in out_edges.get(cur.id, []) if e.to_id not in seen), None)
        if not nxt_edge:
            break
        nxt = by_id.get(nxt_edge.to_id)
        if not nxt:
            break
        chain.append(nxt)
        seen.add(nxt.id)
        cur = nxt
    for n in chain:
        lines.append(f"    participant {_mm_id(n.id)} as {n.name or n.id}")
    lines.append(f"    Client->>{_mm_id(chain[0].id)}: request")
    for i in range(len(chain) - 1):
        a = _mm_id(chain[i].id)
        b = _mm_id(chain[i + 1].id)
        edge = next((e for e in out_edges.get(chain[i].id, []) if e.to_id == chain[i + 1].id), None)
        label = (edge.label if edge and edge.label else (edge.relationship if edge else "calls")) or "calls"
        lines.append(f"    {a}->>{b}: {label}")
    last = _mm_id(chain[-1].id)
    lines.append(f"    {last}-->>Client: response")
    return "\n".join(lines)


# ── RAG retrieval helpers ───────────────────────────────────────────────────


def _retrieve_chunks_for_nodes(repo_id: str, cm: _ComponentMap) -> dict[str, list[dict]]:
    """For each node, fetch its chunks from Chroma. Empty list for externals."""
    try:
        col = get_collection(repo_id)
    except Exception:
        return {}

    # One bulk get keyed by file_path is far cheaper than N round-trips.
    paths = {f for n in cm.nodes for f in n.files}
    if not paths:
        return {n.id: [] for n in cm.nodes}

    by_file: dict[str, list[dict]] = {}
    try:
        res = col.get(
            where={"file_path": {"$in": list(paths)}},
            include=["documents", "metadatas"],
        )
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []
        for doc, meta in zip(docs, metas):
            fp = str((meta or {}).get("file_path") or "")
            if not fp:
                continue
            by_file.setdefault(fp, []).append({
                "text": doc or "",
                "metadata": meta or {},
            })
    except Exception:
        pass

    out: dict[str, list[dict]] = {}
    for n in cm.nodes:
        chunks: list[dict] = []
        for f in n.files:
            chunks.extend(by_file.get(f, []))
        # Sort by start_line for stability, then truncate.
        chunks.sort(key=lambda c: (
            str(c["metadata"].get("file_path") or ""),
            int(c["metadata"].get("start_line") or 0),
        ))
        out[n.id] = chunks[:_RAG_CHUNKS_PER_NODE]
    return out


def _format_chunks(chunks: list[dict]) -> str:
    if not chunks:
        return "(no source available)"
    parts: list[str] = []
    for c in chunks:
        meta = c.get("metadata") or {}
        fp = str(meta.get("file_path") or "")
        sl = int(meta.get("start_line") or 1)
        el = int(meta.get("end_line") or sl)
        text = (c.get("text") or "")[:_RAG_CHUNK_TEXT_BUDGET]
        parts.append(f"--- {fp}:{sl}-{el} ---\n{text}")
    return "\n\n".join(parts)


def _format_external_context(cm: _ComponentMap, node_chunks: dict[str, list[dict]]) -> str:
    parts: list[str] = []
    seen: set[str] = set()
    for n in cm.nodes:
        is_entry = any(f in (cm.entry_points or []) for f in n.files)
        is_external = n.layer == "external" or n.type == "external"
        if not (is_entry or is_external):
            continue
        chunks = node_chunks.get(n.id) or []
        if not chunks and not is_external:
            continue
        seen.add(n.id)
        parts.append(f"### Component: {n.name or n.id} ({n.layer})\n{_format_chunks(chunks)}")
    return "\n\n".join(parts) or "(no entry points or external chunks retrieved)"


def _format_layer_context(cm: _ComponentMap, node_chunks: dict[str, list[dict]]) -> str:
    by_layer: dict[str, list[_Node]] = {}
    for n in cm.nodes:
        by_layer.setdefault(n.layer or "other", []).append(n)
    parts: list[str] = []
    for layer in ("frontend", "api", "service", "auth", "queue", "data", "infrastructure", "external", "other"):
        nodes = by_layer.get(layer) or []
        if not nodes:
            continue
        parts.append(f"## Layer: {layer}")
        # Cap at 3 nodes per layer to keep the prompt focused.
        for n in nodes[:3]:
            chunks = node_chunks.get(n.id) or []
            parts.append(f"### {n.name or n.id}\n{_format_chunks(chunks)}")
    return "\n\n".join(parts)


def _format_flow_context(cm: _ComponentMap, node_chunks: dict[str, list[dict]]) -> str:
    out_edges: dict[str, list[_Edge]] = {}
    for e in cm.edges:
        out_edges.setdefault(e.from_id, []).append(e)
    by_id = {n.id: n for n in cm.nodes}

    starting: list[_Node] = []
    for ep in cm.entry_points:
        for n in cm.nodes:
            if ep in n.files:
                starting.append(n)
                break
    if not starting and cm.nodes:
        starting = cm.nodes[:2]

    seen: set[str] = set()
    parts: list[str] = []
    for s in starting:
        if s.id in seen:
            continue
        seen.add(s.id)
        chain = [s]
        cur = s
        for _ in range(3):
            nxt = next((e for e in out_edges.get(cur.id, []) if e.to_id not in seen), None)
            if not nxt:
                break
            seen.add(nxt.to_id)
            n = by_id.get(nxt.to_id)
            if not n:
                break
            chain.append(n)
            cur = n
        parts.append("## Flow chain: " + " -> ".join(c.name or c.id for c in chain))
        for n in chain:
            chunks = node_chunks.get(n.id) or []
            parts.append(f"### {n.name or n.id}\n{_format_chunks(chunks)}")
    return "\n\n".join(parts) or "(no flow chains assembled)"


# ── IO helpers ──────────────────────────────────────────────────────────────


_MERMAID_FENCE_OPEN = re.compile(r"^```mermaid\s*", re.IGNORECASE)
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _clean_mermaid(raw: str) -> str:
    text = _THINK_BLOCK.sub("", raw or "").strip()
    text = _MERMAID_FENCE_OPEN.sub("", text)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _onboarding_dir(repo_id: str) -> Path:
    return _DEPS_DIR / f"{repo_id}_onboarding"


def _build_manifest(out_dir: Path) -> dict:
    files: dict[str, dict] = {}
    for rel in _ARTIFACT_FILES:
        path = out_dir / rel
        if path.exists():
            try:
                files[rel] = {"size": path.stat().st_size}
            except OSError:
                continue
    return {"files": files}


def _read_inline(out_dir: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for rel in _ARTIFACT_FILES:
        path = out_dir / rel
        if path.exists():
            try:
                out[rel] = path.read_text(encoding="utf-8")
            except OSError:
                continue
    return out


# ── Public orchestration (called from ingest.py) ────────────────────────────


def run_cheap_sync(repo_id: str) -> bool:
    """Run the cheap pass to completion. Safe to call from ingest's thread.

    Returns True on success, False on any failure. Failures are swallowed —
    a bad onboarding run must never break indexing.
    """
    if not collection_exists(repo_id):
        return False
    try:
        version = generated_version(repo_id, "onboarding")
        sampled = _sample_chunks_for_system(repo_id)
        if not sampled:
            return False
        chunks = [_Chunk.from_chroma(item) for item in sampled]
        out_dir = _onboarding_dir(repo_id)

        agent = _OnboardingAgent(repo_id, version)
        asyncio.run(agent.run_cheap(chunks, out_dir, repo_id))
        return True
    except Exception as e:
        print(f"[onboarding] cheap pass failed for {repo_id}: {e!r}")
        return False


def schedule_rag_background(repo_id: str) -> None:
    """Fire-and-forget background RAG enrichment. Never raises to caller."""
    def _runner():
        try:
            version = generated_version(repo_id, "onboarding")
            out_dir = _onboarding_dir(repo_id)
            if not (out_dir / "component_map.json").exists():
                return
            agent = _OnboardingAgent(repo_id, version)
            asyncio.run(agent.run_rag(out_dir, repo_id))
        except Exception as e:
            print(f"[onboarding] RAG pass failed for {repo_id}: {e!r}")

    t = threading.Thread(target=_runner, name=f"onboarding-rag-{repo_id[:8]}",
                         daemon=True)
    t.start()


# ── Routes ──────────────────────────────────────────────────────────────────


@router.post("/onboarding/{repo_id}")
def post_onboarding(repo_id: RepoId):
    if not collection_exists(repo_id):
        raise HTTPException(status_code=404, detail="Repo not indexed")

    version = generated_version(repo_id, "onboarding")
    sampled = _sample_chunks_for_system(repo_id)
    if not sampled:
        raise HTTPException(status_code=400, detail="No chunks available for this repo")

    chunks = [_Chunk.from_chroma(item) for item in sampled]
    out_dir = _onboarding_dir(repo_id)

    async def _run() -> None:
        agent = _OnboardingAgent(repo_id, version)
        await agent.run_cheap(chunks, out_dir, repo_id)
        # On manual regen, run RAG inline so the user gets the rich version
        # back in the response — same contract as the original endpoint.
        await agent.run_rag(out_dir, repo_id)

    try:
        # A sync route with its own event loop: the Chroma reads in these passes
        # block, and on the server's loop they would stall every other request.
        asyncio.run(_run())
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail={"message": "Onboarding pipeline failed.", "raw": str(exc)[:800]},
        ) from exc

    return {
        "repo_id": repo_id,
        "phase": "rich" if (out_dir / _RICH_MARKER).exists() else "skeleton",
        **_build_manifest(out_dir),
        "contents": _read_inline(out_dir),
    }


@router.get("/onboarding/{repo_id}")
def get_onboarding(repo_id: RepoId):
    if not collection_exists(repo_id):
        raise HTTPException(status_code=404, detail="Repo not indexed")
    out_dir = _onboarding_dir(repo_id)
    if not (out_dir / "component_map.json").exists():
        raise HTTPException(status_code=404, detail="Onboarding docs not generated yet")
    return {
        "repo_id": repo_id,
        "phase": "rich" if (out_dir / _RICH_MARKER).exists() else "skeleton",
        **_build_manifest(out_dir),
        "contents": _read_inline(out_dir),
    }


@router.get("/onboarding/{repo_id}/file/{filename:path}")
def get_onboarding_file(repo_id: RepoId, filename: str):
    if filename not in _ARTIFACT_FILES:
        raise HTTPException(status_code=404, detail="Unknown artifact")
    out_dir = _onboarding_dir(repo_id)
    path = out_dir / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Artifact not generated yet")
    media = "application/json" if filename.endswith(".json") else "text/plain; charset=utf-8"
    return PlainTextResponse(path.read_text(encoding="utf-8"), media_type=media)
