"""Shared data types for the agent pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class Message:
    role: Role
    content: str = ""
    # assistant tool-call requests
    tool_calls: list[ToolCall] = field(default_factory=list)
    # for role == "tool": which call this result answers
    tool_call_id: str | None = None
    name: str | None = None
    # base64 data URLs (e.g. "data:image/jpeg;base64,…") for vision models;
    # only meaningful on a user message.
    images: list[str] = field(default_factory=list)
    # base64-encoded WAV audio for audio models (OpenAI input_audio); user-only.
    audio: list[str] = field(default_factory=list)

    def to_openai(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": self.role}
        # OpenAI requires content present (may be null only with tool_calls)
        if self.tool_calls:
            msg["content"] = self.content or None
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": _dumps(tc.arguments)},
                }
                for tc in self.tool_calls
            ]
        elif self.role == "tool":
            msg["content"] = self.content
            msg["tool_call_id"] = self.tool_call_id or ""
            if self.name:
                msg["name"] = self.name
        elif self.images or self.audio:
            # Multimodal content: an optional text part plus image/audio parts
            # (OpenAI / Ollama vision + audio format).
            parts: list[dict[str, Any]] = []
            if self.content:
                parts.append({"type": "text", "text": self.content})
            parts.extend(
                {"type": "image_url", "image_url": {"url": url}} for url in self.images
            )
            parts.extend(
                {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}
                for data in self.audio
            )
            msg["content"] = parts
        else:
            msg["content"] = self.content
        return msg


@dataclass
class ToolSpec:
    """An OpenAI-style function tool the model may call."""

    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema

    def to_openai(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class Completion:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0


def _dumps(obj: Any) -> str:
    import json

    return json.dumps(obj, ensure_ascii=False)
