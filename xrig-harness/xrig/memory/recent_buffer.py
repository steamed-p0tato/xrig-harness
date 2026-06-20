"""Recent-turn working buffer — the live context window.

The plan keeps a small recent-message buffer *separate* from Graphiti so live
conversational coherence never depends on graph recall latency/quality.
Persisted as JSON per session under ``<home>/memory/recent/``.
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path

from xrig.types import Message


class RecentBuffer:
    def __init__(self, root: Path, max_turns: int = 12):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        # max_turns counts user/assistant exchanges; store ~2x messages.
        self.max_messages = max_turns * 2

    def _path(self, session_key: str) -> Path:
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in session_key)
        return self.root / f"{safe}.json"

    def load(self, session_key: str) -> list[Message]:
        p = self._path(session_key)
        if not p.is_file():
            return []
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []
        return [Message(role=m["role"], content=m.get("content", "")) for m in raw]

    def append(self, session_key: str, messages: list[Message]) -> None:
        # Only persist plain user/assistant text in the live buffer; tool noise
        # and system prompts are rebuilt each turn.
        keep = [m for m in messages if m.role in ("user", "assistant") and m.content]
        existing = self.load(session_key)
        existing.extend(keep)
        trimmed = deque(existing, maxlen=self.max_messages)
        data = [{"role": m.role, "content": m.content} for m in trimmed]
        self._path(session_key).write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def clear(self, session_key: str) -> None:
        p = self._path(session_key)
        if p.is_file():
            p.unlink()
