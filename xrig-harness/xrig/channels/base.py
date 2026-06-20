"""Channel abstraction for chat platforms (WhatsApp).

A channel receives inbound messages from a chat platform and hands them to a
``Dispatch`` callback (which runs an agent turn and returns the reply text). The
channel is responsible for delivering that reply back to the platform.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable

# (session_key, user_text, images=…, audio=…) -> assistant reply.
# `images` are base64 data URLs; `audio` are base64 WAV clips (both optional).
Dispatch = Callable[..., Awaitable[str]]


class Channel(ABC):
    name: str = "channel"

    @abstractmethod
    async def start(self, dispatch: Dispatch) -> None:
        """Begin receiving messages; call ``dispatch`` per inbound message."""

    @abstractmethod
    async def stop(self) -> None:
        """Stop receiving and release resources."""

    @staticmethod
    def session_key(channel: str, chat_id: str | int) -> str:
        """Stable per-conversation memory scope (Graphiti group_id).

        Graphiti group_ids allow only alphanumerics, dashes, underscores — so
        non-conforming chat ids (JIDs with @/.) are sanitised.
        """
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(chat_id))
        return f"{channel}_{safe}"
