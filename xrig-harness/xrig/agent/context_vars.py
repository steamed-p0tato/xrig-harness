"""Per-turn context for tools.

Tools receive only their JSON args, so anything turn-scoped (the memory session)
is passed via a ContextVar the agent loop sets before invoking tools.
"""

from __future__ import annotations

from contextvars import ContextVar

current_session: ContextVar[str] = ContextVar("current_session", default="default")
