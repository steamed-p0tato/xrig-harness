"""Graphiti temporal memory backend.

Replaces the Go product's Seahorse + flat ``MEMORY.md``. Each turn is ingested
as a Graphiti *episode*; the LLM (local Gemma via llama-server) extracts entities
and bi-temporal facts (``valid_at`` / ``invalid_at``), and recall fuses BM25 +
vector + graph traversal (RRF — no cloud cross-encoder).

Embedded storage: ``redislite.AsyncFalkorDB`` (file-backed FalkorDB, no server).
Embeddings: local fastembed. Extraction LLM: the OpenAI-compatible llama-server.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path

from xrig.config import Settings
from xrig.memory.embedder import FastEmbedEmbedder
from xrig.memory.recent_buffer import RecentBuffer
from xrig.types import Message


def _now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


class GraphitiMemory:
    """Implements the loop's MemoryBackend protocol (recall/recent/ingest)."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._graphiti = None  # graphiti_core.Graphiti
        self._db = None  # redislite.AsyncFalkorDB
        self._recipe = None
        self.recent_buffer = RecentBuffer(
            settings.memory_dir / "recent", settings.memory.recent_buffer_turns
        )

    # --------------------------------------------------------------- lifecycle
    async def start(self) -> None:
        from graphiti_core import Graphiti
        from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
        from graphiti_core.driver.falkordb_driver import FalkorDriver
        from graphiti_core.llm_client.config import LLMConfig
        from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
        from graphiti_core.search.search_config_recipes import EDGE_HYBRID_SEARCH_RRF
        from redislite import AsyncFalkorDB

        self.settings.ensure_dirs()
        db_path = self.settings.resolved_falkordb_path()
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        # Embedded, file-backed FalkorDB (no server).
        self._db = AsyncFalkorDB(dbfilename=db_path)
        driver = FalkorDriver(falkor_db=self._db, database=self.settings.memory.database)

        # Extraction LLM + reranker both point at the local llama-server.
        llm_config = LLMConfig(
            api_key="sk-local",  # llama-server ignores it
            model=self.settings.llama.alias,
            base_url=self.settings.llama.base_url,
            temperature=0.0,
        )
        # Generic client (no OpenAI reasoning/schema-specific params). json_schema
        # mode → llama.cpp grammar-constrains output to the target schema, so the
        # model can't echo the schema instead of an instance (Risk #3 fix).
        llm_client = OpenAIGenericClient(
            config=llm_config,
            structured_output_mode=self.settings.memory.structured_output_mode,
        )
        # Reranker is constructed for completeness; RRF recipe means it isn't
        # invoked on the recall hot path, so no extra LLM calls during recall.
        reranker = OpenAIRerankerClient(config=llm_config)

        embedder = FastEmbedEmbedder(self.settings.memory.embedder_model)

        self._graphiti = Graphiti(
            graph_driver=driver,
            llm_client=llm_client,
            embedder=embedder,
            cross_encoder=reranker,
        )
        self._recipe = EDGE_HYBRID_SEARCH_RRF.model_copy(deep=True)
        self._recipe.limit = self.settings.memory.search_limit

        await self._graphiti.build_indices_and_constraints()

    async def close(self) -> None:
        # Force the embedded FalkorDB to flush its RDB to disk. redislite's
        # sync __del__ calls an async shutdown that never gets awaited, so
        # without an explicit SAVE the graph is lost across restarts.
        pid = None
        redis_dir = None
        if self._db is not None:
            try:
                conn = self._db.connection
                pid = getattr(conn, "pid", None)
                redis_dir = getattr(conn, "redis_dir", None)
                await conn.execute_command("SAVE")
            except Exception:
                pass
        if self._graphiti is not None:
            await self._graphiti.close()
            self._graphiti = None
        if self._db is not None:
            try:
                await self._db.aclose()
            except Exception:
                pass
            self._db = None
        # Reap the redislite redis-server subprocess (its async shutdown is never
        # awaited, so it would otherwise leak and accumulate across restarts).
        if pid:
            import contextlib
            import os
            import signal

            with contextlib.suppress(ProcessLookupError, OSError):
                os.kill(int(pid), signal.SIGTERM)
        if redis_dir:
            import shutil

            shutil.rmtree(redis_dir, ignore_errors=True)

    # ----------------------------------------------------------- MemoryBackend
    async def ingest(self, session_key: str, messages: list[Message]) -> None:
        # Always update the live buffer (cheap, no LLM).
        self.recent_buffer.append(session_key, messages)
        if self._graphiti is None:
            return
        body = self._episode_body(messages)
        if not body.strip():
            return
        await self._graphiti.add_episode(
            name=f"turn@{_now().isoformat()}",
            episode_body=body,
            source_description=f"chat session {session_key}",
            reference_time=_now(),
            group_id=session_key,
        )

    async def recent(self, session_key: str) -> list[Message]:
        return self.recent_buffer.load(session_key)

    async def remember(self, session_key: str, fact: str) -> None:
        """Explicitly store a fact (used by the remember_fact tool)."""
        if self._graphiti is None or not fact.strip():
            return
        await self._graphiti.add_episode(
            name=f"fact@{_now().isoformat()}",
            episode_body=fact,
            source_description=f"explicit fact from session {session_key}",
            reference_time=_now(),
            group_id=session_key,
        )

    async def recall(self, session_key: str, query: str) -> str:
        return await self.recall_in(session_key, query)

    @property
    def ready(self) -> bool:
        return self._graphiti is not None

    async def recall_in(self, group_id: str, query: str) -> str:
        """Search a specific group (a conversation session OR a knowledge graph)."""
        if self._graphiti is None or not query.strip():
            return ""
        results = await self._graphiti.search_(
            query=query, config=self._recipe, group_ids=[group_id]
        )
        return self._format_edges(getattr(results, "edges", []))

    async def add_document(self, group_id: str, name: str, body: str) -> None:
        """Ingest a chunk of a document into a knowledge-graph group."""
        if self._graphiti is None or not body.strip():
            return
        from graphiti_core.nodes import EpisodeType

        await self._graphiti.add_episode(
            name=name,
            episode_body=body,
            source_description=f"knowledge graph {group_id}",
            reference_time=_now(),
            source=EpisodeType.text,
            group_id=group_id,
        )

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _episode_body(messages: list[Message]) -> str:
        lines: list[str] = []
        for m in messages:
            if m.role in ("user", "assistant") and m.content:
                speaker = "User" if m.role == "user" else "Assistant"
                lines.append(f"{speaker}: {m.content}")
        return "\n".join(lines)

    @staticmethod
    def _format_edges(edges: list) -> str:
        if not edges:
            return ""
        lines: list[str] = []
        for e in edges:
            fact = getattr(e, "fact", None) or str(e)
            valid_at = getattr(e, "valid_at", None)
            invalid_at = getattr(e, "invalid_at", None)
            stamp = ""
            if valid_at:
                stamp = f" (since {valid_at:%Y-%m-%d})" if hasattr(valid_at, "year") else ""
            if invalid_at:
                # A superseded fact — note it so the model doesn't over-trust it.
                stamp += " [superseded]"
            lines.append(f"- {fact}{stamp}")
        return "Relevant memory:\n" + "\n".join(lines)
