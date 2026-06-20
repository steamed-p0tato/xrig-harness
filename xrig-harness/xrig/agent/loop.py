"""Async agent turn loop.

Ports the Go turn pipeline (``pkg/agent`` turn_coord / pipeline_*) at a high
level: assemble → call model → run tool calls → finalize. Memory is optional so
the M0 one-shot path works before Graphiti is wired (M1).

Flow per user turn:
  1. assemble: build system prompt (with memory recall) + recent buffer + user msg
  2. call: ask the model, with tool specs
  3. tools: if the model requested tool calls, run them and loop (bounded)
  4. finalize: return assistant text; ingest the exchange into memory
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Protocol

log = logging.getLogger("xrig.agent.loop")

# Keep references to fire-and-forget memory writes so they aren't GC'd mid-flight.
_BG_TASKS: set[asyncio.Task] = set()


def _fire_and_forget(coro) -> None:
    task = asyncio.create_task(coro)
    _BG_TASKS.add(task)
    task.add_done_callback(_BG_TASKS.discard)

from xrig.agent.context_vars import current_session
from xrig.agent.prompt import PromptBuilder
from xrig.agent.tools import ToolRegistry
from xrig.config import AgentSettings
from xrig.providers.llama_cpp import LlamaCppProvider
from xrig.types import Message


class MemoryBackend(Protocol):
    """Subset of the memory API the loop needs (see memory.graphiti_memory)."""

    async def recall(self, session_key: str, query: str) -> str: ...

    async def recent(self, session_key: str) -> list[Message]: ...

    async def ingest(self, session_key: str, messages: list[Message]) -> None: ...


@dataclass
class TurnResult:
    text: str
    tool_iterations: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class AgentLoop:
    provider: LlamaCppProvider
    settings: AgentSettings
    tools: ToolRegistry = field(default_factory=ToolRegistry)
    memory: MemoryBackend | None = None
    # (session_key, query) -> extra context from the active knowledge graph
    knowledge_recall: "Callable[[str, str], Awaitable[str]] | None" = None

    async def _with_knowledge(self, session_key: str, query: str, recall: str) -> str:
        """Append active-knowledge-graph recall to the memory context."""
        if self.knowledge_recall is None:
            return recall
        kg = await self.knowledge_recall(session_key, query)
        if not kg:
            return recall
        return f"{recall}\n\n{kg}".strip() if recall else kg

    async def run_turn(
        self,
        user_text: str,
        session_key: str = "local",
        images: list[str] | None = None,
        audio: list[str] | None = None,
    ) -> TurnResult:
        current_session.set(session_key)
        recall = ""
        history: list[Message] = []
        if self.memory is not None:
            recall = await self.memory.recall(session_key, user_text)
            history = await self.memory.recent(session_key)
        recall = await self._with_knowledge(session_key, user_text, recall)

        prompt = PromptBuilder(
            kernel=self.settings.system_prompt or PromptBuilder.kernel,
            capability=self.tools.catalogue(),
            memory_context=recall,
        )
        messages: list[Message] = [Message(role="system", content=prompt.build_system_prompt())]
        messages.extend(history)
        user_msg = Message(
            role="user", content=user_text, images=images or [], audio=audio or []
        )
        messages.append(user_msg)

        iterations = 0
        ptoks = ctoks = 0
        final_text = ""
        new_messages: list[Message] = [user_msg]

        while iterations <= self.settings.max_tool_iterations:
            completion = await self.provider.complete(
                messages,
                tools=self.tools.specs() or None,
                temperature=self.settings.temperature,
                max_tokens=self.settings.max_tokens,
            )
            ptoks += completion.prompt_tokens
            ctoks += completion.completion_tokens

            assistant = Message(
                role="assistant",
                content=completion.content,
                tool_calls=completion.tool_calls,
            )
            messages.append(assistant)
            new_messages.append(assistant)

            if not completion.tool_calls:
                final_text = completion.content
                break

            iterations += 1
            for call in completion.tool_calls:
                result = await self.tools.invoke(call.name, call.arguments)
                tool_msg = Message(
                    role="tool",
                    content=result,
                    tool_call_id=call.id,
                    name=call.name,
                )
                messages.append(tool_msg)
                new_messages.append(tool_msg)

        if self.memory is not None:
            # Persisting to memory must never sink the turn: the reply is already
            # computed. Ingest can fail (e.g. Graphiti's extraction LLM is the
            # llama-server, which is stopped while the active provider is Ollama).
            try:
                await self.memory.ingest(session_key, new_messages)
            except Exception as exc:
                log.warning("memory ingest failed (reply still returned): %s", exc)

        return TurnResult(
            text=final_text,
            tool_iterations=iterations,
            prompt_tokens=ptoks,
            completion_tokens=ctoks,
        )

    async def converse(self, user_text: str, session_key: str = "local"):
        """Tool-aware turn for the chat UI. Yields event dicts:
          {"type": "tool", "name": ...}  — a tool was invoked
          {"type": "token", "text": ...} — assistant text (whole, post-tool-loop)
        Memory recall feeds the prompt; the exchange is ingested in the background.
        """
        current_session.set(session_key)
        recall = ""
        history: list[Message] = []
        if self.memory is not None:
            recall = await self.memory.recall(session_key, user_text)
            history = await self.memory.recent(session_key)
        recall = await self._with_knowledge(session_key, user_text, recall)

        prompt = PromptBuilder(
            kernel=self.settings.system_prompt or PromptBuilder.kernel,
            capability=self.tools.catalogue(),
            memory_context=recall,
        )
        messages: list[Message] = [Message(role="system", content=prompt.build_system_prompt())]
        messages.extend(history)
        user_msg = Message(role="user", content=user_text)
        messages.append(user_msg)
        new_messages: list[Message] = [user_msg]

        iterations = 0
        while iterations <= self.settings.max_tool_iterations:
            completion = await self.provider.complete(
                messages,
                tools=self.tools.specs() or None,
                temperature=self.settings.temperature,
                max_tokens=self.settings.max_tokens,
            )
            assistant = Message(
                role="assistant", content=completion.content, tool_calls=completion.tool_calls
            )
            messages.append(assistant)
            new_messages.append(assistant)

            if not completion.tool_calls:
                if completion.content:
                    yield {"type": "token", "text": completion.content}
                break

            iterations += 1
            for call in completion.tool_calls:
                yield {"type": "tool", "name": call.name, "args": call.arguments}
                result = await self.tools.invoke(call.name, call.arguments)
                messages.append(
                    Message(role="tool", content=result, tool_call_id=call.id, name=call.name)
                )
                new_messages.append(messages[-1])

        if self.memory is not None:
            _fire_and_forget(self.memory.ingest(session_key, new_messages))

    async def stream_turn(
        self, user_text: str, session_key: str = "local"
    ) -> AsyncIterator[str]:
        """Stream the assistant reply token-by-token (no tool loop — used by the
        chat WebSocket). Memory recall feeds the prompt; the full exchange is
        ingested once streaming completes."""
        recall = ""
        history: list[Message] = []
        if self.memory is not None:
            recall = await self.memory.recall(session_key, user_text)
            history = await self.memory.recent(session_key)

        prompt = PromptBuilder(
            kernel=self.settings.system_prompt or PromptBuilder.kernel,
            capability=self.tools.catalogue(),
            memory_context=recall,
        )
        messages: list[Message] = [Message(role="system", content=prompt.build_system_prompt())]
        messages.extend(history)
        user_msg = Message(role="user", content=user_text)
        messages.append(user_msg)

        chunks: list[str] = []
        async for piece in self.provider.stream(
            messages,
            temperature=self.settings.temperature,
            max_tokens=self.settings.max_tokens,
        ):
            chunks.append(piece)
            yield piece

        if self.memory is not None:
            assistant = Message(role="assistant", content="".join(chunks))
            # Memory extraction is slow on CPU (~90s with a 7B); don't block the
            # chat turn on it. The recent-buffer write inside ingest is instant;
            # the Graphiti episode lands in the background.
            _fire_and_forget(self.memory.ingest(session_key, [user_msg, assistant]))
