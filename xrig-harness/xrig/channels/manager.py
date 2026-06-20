"""Channel manager — starts enabled channels and routes inbound messages
through the agent loop (with memory) to a reply.
"""

from __future__ import annotations

import logging

from xrig.channels.base import Channel
from xrig.web.runtime import Runtime

log = logging.getLogger("xrig.channels")


class ChannelManager:
    def __init__(self, runtime: Runtime):
        self.runtime = runtime
        self.channels: list[Channel] = []

    def _build_enabled(self) -> list[Channel]:
        out: list[Channel] = []
        ch = self.runtime.settings.channels
        if ch.whatsapp.enabled:
            from xrig.channels.whatsapp import WhatsAppChannel

            out.append(WhatsAppChannel(self.runtime.settings))
        return out

    async def _dispatch(
        self,
        session_key: str,
        text: str,
        images: list[str] | None = None,
        audio: list[str] | None = None,
    ) -> str:
        if not await self.runtime.llama_ready():
            return "The model isn't loaded yet — try again once it's running."
        loop = self.runtime.agent_loop()
        result = await loop.run_turn(
            text, session_key=session_key, images=images, audio=audio
        )
        return result.text or "(no response)"

    async def start(self) -> None:
        self.channels = self._build_enabled()
        for c in self.channels:
            log.info("starting channel: %s", c.name)
            await c.start(self._dispatch)

    async def stop(self) -> None:
        for c in self.channels:
            try:
                await c.stop()
            except Exception as exc:  # never let one channel block shutdown
                log.warning("error stopping %s: %s", c.name, exc)
        self.channels = []
