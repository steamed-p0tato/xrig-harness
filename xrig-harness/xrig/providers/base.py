"""Shared async client for any OpenAI-compatible ``/v1/chat/completions`` endpoint.

Both the llama.cpp (`providers/llama_cpp.py`) and Ollama (`providers/ollama.py`)
providers speak the same OpenAI wire format, so the request/response/stream logic
lives here once. Subclasses only supply the base URL, model name, and a
backend-specific :meth:`health` check.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from typing import Any

import httpx

from xrig.types import Completion, Message, ToolCall, ToolSpec

_THINK_BLOCK = re.compile(r"(?s)<think>.*?</think>")


class ProviderError(RuntimeError):
    """Raised when a backend returns an error or is unreachable."""


class OpenAIChatProvider:
    label = "model server"  # used in error messages; overridden per backend

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        timeout: float,
        client: httpx.AsyncClient | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._client = client or httpx.AsyncClient(timeout=timeout)
        self._owns_client = client is None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> "OpenAIChatProvider":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    @property
    def _root(self) -> str:
        """The server root (base URL without the trailing ``/v1``)."""
        return self.base_url.removesuffix("/v1")

    # ------------------------------------------------------------------ health
    async def health(self) -> bool:  # pragma: no cover - overridden
        raise NotImplementedError

    # ------------------------------------------------------------- completions
    def _payload(
        self, messages: list[Message], tools: list[ToolSpec] | None, *, stream: bool
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [m.to_openai() for m in messages],
            "stream": stream,
        }
        if tools:
            payload["tools"] = [t.to_openai() for t in tools]
            payload["tool_choice"] = "auto"
        return payload

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Completion:
        payload = self._payload(messages, tools, stream=False)
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        url = self.base_url + "/chat/completions"
        try:
            resp = await self._client.post(url, json=payload)
        except httpx.HTTPError as exc:
            raise ProviderError(f"{self.label} unreachable at {url}: {exc}") from exc
        if resp.status_code != 200:
            raise ProviderError(f"{self.label} {resp.status_code}: {resp.text[:500]}")

        data = resp.json()
        choice = data["choices"][0]
        msg = choice.get("message", {})
        usage = data.get("usage", {})
        return Completion(
            content=_message_text(msg),
            tool_calls=_parse_tool_calls(msg.get("tool_calls")),
            finish_reason=choice.get("finish_reason"),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
        )

    async def stream(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        """Yield content deltas as they arrive (SSE). Tool-call streaming is not
        surfaced here — use :meth:`complete` when tools are in play."""
        payload = self._payload(messages, tools, stream=True)
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        url = self.base_url + "/chat/completions"
        try:
            async with self._client.stream("POST", url, json=payload) as resp:
                if resp.status_code != 200:
                    body = await resp.aread()
                    raise ProviderError(f"{self.label} {resp.status_code}: {body[:500]!r}")
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:") :].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    delta = chunk["choices"][0].get("delta", {})
                    piece = delta.get("content")
                    if piece:
                        yield piece
        except httpx.HTTPError as exc:
            raise ProviderError(f"{self.label} stream failed at {url}: {exc}") from exc


def _message_text(msg: dict[str, Any]) -> str:
    """Extract the assistant's answer, robust to thinking models.

    Some models leak chain-of-thought into ``content`` wrapped in
    ``<think>…</think>`` (sometimes only a stray closing tag) — keep just the
    answer. If ``content`` ends up empty (e.g. a thinking model that routed its
    whole reply into a separate ``reasoning`` field, or whose answer was cut off
    by the token budget), fall back to that reasoning so the chat never goes
    silent.
    """
    content = msg.get("content") or ""
    if "</think>" in content:
        content = content.rsplit("</think>", 1)[-1]
    content = _THINK_BLOCK.sub("", content).strip()
    if content:
        return content
    return (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()


def _parse_tool_calls(raw: list[dict[str, Any]] | None) -> list[ToolCall]:
    if not raw:
        return []
    calls: list[ToolCall] = []
    for item in raw:
        fn = item.get("function", {})
        args_raw = fn.get("arguments") or "{}"
        try:
            args = json.loads(args_raw) if isinstance(args_raw, str) else dict(args_raw)
        except json.JSONDecodeError:
            args = {"_raw": args_raw}
        calls.append(ToolCall(id=item.get("id", ""), name=fn.get("name", ""), arguments=args))
    return calls
