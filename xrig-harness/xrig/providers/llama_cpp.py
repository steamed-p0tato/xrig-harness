"""Async OpenAI-compatible client for a local ``llama-server`` (llama.cpp).

Ports the role of the Go ``pkg/providers`` llama-cpp provider. Talks to the
``/v1/chat/completions`` endpoint llama-server exposes (default port 18791).
The wire logic lives in :class:`xrig.providers.base.OpenAIChatProvider`; this
subclass only supplies the model alias and llama-server's ``/health`` probe.
"""

from __future__ import annotations

import httpx

from xrig.config import LlamaSettings
from xrig.providers.base import OpenAIChatProvider, ProviderError

# Back-compat alias: callers historically caught ``LlamaError``.
LlamaError = ProviderError


class LlamaCppProvider(OpenAIChatProvider):
    label = "llama-server"

    def __init__(self, settings: LlamaSettings, client: httpx.AsyncClient | None = None):
        super().__init__(
            base_url=settings.base_url,
            model=settings.alias,
            timeout=settings.request_timeout_s,
            client=client,
        )
        self.settings = settings

    async def health(self) -> bool:
        """llama-server exposes /health (note: not under /v1)."""
        url = self._root + "/health"
        try:
            resp = await self._client.get(url, timeout=5.0)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False
