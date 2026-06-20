"""Knowledge-graph registry + builder.

Each knowledge graph is a Graphiti group ``kg:<slug>`` in the shared embedded
FalkorDB. Building = extract text from the file, chunk it, and ingest each chunk
as a Graphiti episode (entity/edge extraction by the local LLM). A JSON registry
tracks each KG's status and build progress.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import re
from pathlib import Path

from xrig.knowledge.extract import chunk_text, extract_text


def _slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return s or "kg"


def group_id(slug: str) -> str:
    # Graphiti group_ids allow only alphanumerics, dashes, underscores (no ':').
    return f"kg_{slug}"


class KnowledgeStore:
    def __init__(self, root: Path, memory=None):
        self.root = root
        self.uploads = root / "uploads"
        self.registry_path = root / "registry.json"
        self.memory = memory
        self.root.mkdir(parents=True, exist_ok=True)
        self.uploads.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()

    # ----------------------------------------------------------- registry io
    def _load(self) -> list[dict]:
        if self.registry_path.is_file():
            try:
                return json.loads(self.registry_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                return []
        return []

    def _save(self, entries: list[dict]) -> None:
        self.registry_path.write_text(
            json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def list_kgs(self) -> list[dict]:
        return self._load()

    def get(self, slug: str) -> dict | None:
        return next((e for e in self._load() if e["slug"] == slug), None)

    async def _update(self, slug: str, **fields) -> None:
        async with self._lock:
            entries = self._load()
            for e in entries:
                if e["slug"] == slug:
                    e.update(fields)
            self._save(entries)

    # ----------------------------------------------------------- lifecycle
    async def create(self, name: str, source: str) -> str:
        base = _slug(name)
        async with self._lock:
            entries = self._load()
            existing = {e["slug"] for e in entries}
            slug = base
            n = 2
            while slug in existing:
                slug = f"{base}-{n}"
                n += 1
            entries.append(
                {
                    "slug": slug,
                    "name": name,
                    "filename": source,
                    "status": "pending",
                    "done": 0,
                    "total": 0,
                    "files": 0,
                    "skipped": 0,
                    "error": None,
                    "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
                }
            )
            self._save(entries)
        return slug

    async def build(self, slug: str, paths: list[Path]) -> None:
        """Extract → chunk → ingest every file's chunks into one Graphiti group.

        Unreadable/binary files are skipped (counted), not fatal. Each chunk is
        labelled with its source file so recall can attribute facts.
        """
        if self.memory is None or not self.memory.ready:
            await self._update(slug, status="error", error="memory backend unavailable")
            return

        chunks: list[tuple[str, str]] = []  # (file label, chunk text)
        skipped = 0
        for p in paths:
            try:
                text = extract_text(p)
            except Exception:
                skipped += 1
                continue
            label = p.name
            for ch in chunk_text(text):
                chunks.append((label, ch))

        if not chunks:
            await self._update(
                slug, status="error", error="no extractable text", files=len(paths), skipped=skipped
            )
            return

        await self._update(
            slug, status="building", total=len(chunks), done=0, error=None,
            files=len(paths), skipped=skipped,
        )
        gid = group_id(slug)
        for i, (label, chunk) in enumerate(chunks, 1):
            try:
                await self.memory.add_document(gid, f"{slug}-{label}-{i}", chunk)
            except Exception as exc:
                await self._update(slug, status="error", error=f"chunk {i} ({label}): {exc}")
                return
            await self._update(slug, done=i)
        await self._update(slug, status="ready")

    async def recall(self, slug: str, query: str) -> str:
        if self.memory is None:
            return ""
        return await self.memory.recall_in(group_id(slug), query)
