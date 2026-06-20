"""Shared app runtime: the long-lived objects the web app and channels share.

One ``Runtime`` per process holds the llama manager, provider, Graphiti memory,
and a factory for per-turn agent loops. Created in the FastAPI lifespan.
"""

from __future__ import annotations

import logging

from xrig.agent.loop import AgentLoop
from xrig.agent.tools import ToolRegistry
from xrig.config import Settings, get_settings
from xrig.providers.base import OpenAIChatProvider
from xrig.providers.llama_cpp import LlamaCppProvider
from xrig.providers.ollama import OllamaProvider
from xrig.services.llama_manager import LlamaManager

log = logging.getLogger("xrig.runtime")


class Runtime:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.llama = LlamaManager(self.settings.llama)
        self.provider: OpenAIChatProvider = self._build_provider()
        self.tools = ToolRegistry()
        self.memory = None  # GraphitiMemory | None
        self.knowledge = None  # KnowledgeStore | None
        self.active_kg: dict[str, str] = {}  # session_key -> kg slug
        self.conversations = None  # ConversationStore

    async def start(self, enable_memory: bool | None = None) -> None:
        self.settings.ensure_dirs()
        if enable_memory is None:
            enable_memory = self.settings.memory.enabled
        if enable_memory:
            try:
                from xrig.memory.graphiti_memory import GraphitiMemory

                self.memory = GraphitiMemory(self.settings)
                await self.memory.start()
                log.info("Graphiti memory started")
            except Exception as exc:  # degrade gracefully — app still boots
                log.warning("memory disabled: %s", exc)
                self.memory = None

        from xrig.knowledge.store import KnowledgeStore

        self.knowledge = KnowledgeStore(self.settings.home / "knowledge", self.memory)

        from xrig.conversations import ConversationStore

        self.conversations = ConversationStore(self.settings.home / "conversations")

        from xrig.agent.native_tools import register_default_tools

        register_default_tools(self.tools, self.memory, self.settings, self)
        log.info("registered tools: %s", [s.name for s in self.tools.specs()])

    async def stop(self) -> None:
        await self.provider.aclose()
        await self.llama.stop()
        if self.memory is not None:
            await self.memory.close()

    # ----------------------------------------------------------- provider mgmt
    def _build_provider(self) -> OpenAIChatProvider:
        if self.settings.provider == "ollama":
            return OllamaProvider(self.settings.ollama)
        return LlamaCppProvider(self.settings.llama)

    async def _swap_provider(self) -> None:
        """Rebuild ``self.provider`` from current settings, closing the old one."""
        old = self.provider
        self.provider = self._build_provider()
        if old is not None:
            await old.aclose()

    async def use_provider(self, kind: str) -> None:
        """Switch the active backend ('llama_cpp' | 'ollama') and persist it."""
        kind = "ollama" if kind == "ollama" else "llama_cpp"
        if kind == self.settings.provider:
            return
        if kind == "ollama":
            # Ollama runs its own service; free any llama.cpp VRAM we were holding.
            await self.llama.stop()
        self.settings.provider = kind
        await self._swap_provider()
        self.settings.save()

    async def set_ollama_model(self, model: str) -> None:
        """Select an Ollama model (switching the active provider to Ollama)."""
        model = (model or "").strip()
        if not model:
            return
        self.settings.ollama.model = model
        self.settings.provider = "ollama"
        await self.llama.stop()
        await self._swap_provider()
        self.settings.save()

    def agent_loop(self) -> AgentLoop:
        return AgentLoop(
            provider=self.provider,
            settings=self.settings.agent,
            tools=self.tools,
            memory=self.memory,
            knowledge_recall=self._knowledge_recall,
        )

    async def _knowledge_recall(self, session_key: str, query: str) -> str:
        slug = self.active_kg.get(session_key)
        if not slug or self.knowledge is None:
            return ""
        out = await self.knowledge.recall(slug, query)
        return f"Selected knowledge graph «{slug}»:\n{out}" if out else ""

    async def llama_ready(self) -> bool:
        return await self.provider.health()
