"""Async client for a local Ollama server.

Ollama exposes an OpenAI-compatible API at ``/v1`` (so completions/streaming/tool
calls reuse :class:`xrig.providers.base.OpenAIChatProvider`) plus a native
``/api/tags`` endpoint we use for health and listing installed models. Unlike
llama.cpp there is no subprocess to manage — Ollama runs as its own service and
loads models on demand, so picking a model is just setting its name.
"""

from __future__ import annotations

from typing import Any

import httpx

from xrig.config import OllamaSettings
from xrig.providers.base import OpenAIChatProvider
from xrig.types import Message, ToolSpec


class OllamaProvider(OpenAIChatProvider):
    label = "ollama"

    def __init__(self, settings: OllamaSettings, client: httpx.AsyncClient | None = None):
        super().__init__(
            base_url=settings.base_url,
            model=settings.model,
            timeout=settings.request_timeout_s,
            client=client,
        )
        self.settings = settings

    def _payload(
        self, messages: list[Message], tools: list[ToolSpec] | None, *, stream: bool
    ) -> dict[str, Any]:
        payload = super()._payload(messages, tools, stream=stream)
        # Control thinking for reasoning-capable models (e.g. gemma4, lfm2.5):
        # "none" makes them answer directly instead of spending the token budget
        # on chain-of-thought (which can leave `content` empty).
        if self.settings.reasoning_effort:
            payload["reasoning_effort"] = self.settings.reasoning_effort
        return payload

    async def health(self) -> bool:
        try:
            resp = await self._client.get(self._root + "/api/tags", timeout=5.0)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    async def list_models(self) -> list[str]:
        """Names of models installed in Ollama (``ollama list``)."""
        try:
            resp = await self._client.get(self._root + "/api/tags", timeout=5.0)
            data = resp.json()
        except (httpx.HTTPError, ValueError):
            return []
        return [m["name"] for m in data.get("models", []) if m.get("name")]
