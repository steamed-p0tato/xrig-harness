"""Conversation history store — multiple chats, each with a full transcript.

Each conversation's id doubles as the memory session key (a Graphiti group), so
every chat has its own temporal-memory context. Registry tracks title / pinned /
timestamps; transcripts are stored one JSON file per conversation.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import os
from pathlib import Path

from xrig.types import Message


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def _new_id() -> str:
    # alphanumeric → valid as a Graphiti group_id
    return "chat_" + os.urandom(6).hex()


class ConversationStore:
    def __init__(self, root: Path):
        self.root = root
        self.transcripts = root / "transcripts"
        self.registry_path = root / "registry.json"
        self.root.mkdir(parents=True, exist_ok=True)
        self.transcripts.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()

    # ----------------------------------------------------------- registry
    def _load(self) -> list[dict]:
        if self.registry_path.is_file():
            try:
                return json.loads(self.registry_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                return []
        return []

    def _save(self, entries: list[dict]) -> None:
        self.registry_path.write_text(
            json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def list(self) -> list[dict]:
        """Pinned first, then most-recently-updated (newest first)."""
        entries = self._load()
        entries.sort(key=lambda e: e.get("updated_at", ""), reverse=True)  # newest first
        entries.sort(key=lambda e: not e.get("pinned"))  # stable → pinned on top
        return entries

    def get(self, cid: str) -> dict | None:
        return next((e for e in self._load() if e["id"] == cid), None)

    def exists(self, cid: str) -> bool:
        return self.get(cid) is not None

    # ----------------------------------------------------------- mutations
    async def create(self, title: str = "New chat") -> str:
        cid = _new_id()
        async with self._lock:
            entries = self._load()
            entries.append(
                {"id": cid, "title": title, "pinned": False, "created_at": _now(), "updated_at": _now()}
            )
            self._save(entries)
        return cid

    async def delete(self, cid: str) -> None:
        async with self._lock:
            entries = [e for e in self._load() if e["id"] != cid]
            self._save(entries)
        p = self.transcripts / f"{cid}.json"
        if p.is_file():
            p.unlink()

    async def set_pinned(self, cid: str, pinned: bool) -> None:
        async with self._lock:
            entries = self._load()
            for e in entries:
                if e["id"] == cid:
                    e["pinned"] = pinned
            self._save(entries)

    async def append(self, cid: str, role: str, content: str) -> None:
        """Append a message; auto-title from the first user message."""
        async with self._lock:
            entries = self._load()
            entry = next((e for e in entries if e["id"] == cid), None)
            if entry is None:  # conversation was deleted mid-flight
                return
            entry["updated_at"] = _now()
            if role == "user" and entry.get("title") in (None, "", "New chat"):
                entry["title"] = (content[:48] + "…") if len(content) > 48 else content
            self._save(entries)

        p = self.transcripts / f"{cid}.json"
        msgs = self._read_transcript(p)
        msgs.append({"role": role, "content": content})
        p.write_text(json.dumps(msgs, ensure_ascii=False), encoding="utf-8")

    # ----------------------------------------------------------- transcript
    @staticmethod
    def _read_transcript(p: Path) -> list[dict]:
        if p.is_file():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                return []
        return []

    def messages(self, cid: str) -> list[Message]:
        raw = self._read_transcript(self.transcripts / f"{cid}.json")
        return [Message(role=m["role"], content=m.get("content", "")) for m in raw]
