"""Layered system-prompt assembly.

Ports the Go ``pkg/agent/prompt.go`` 5-layer model:
kernel → instruction → capability → context → turn. In the Python rewrite the
*context* layer is fed by Graphiti recall (relevant prior facts) instead of the
Seahorse conversation summary + flat MEMORY.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

DEFAULT_KERNEL = (
    "You are Kai, a helpful AI assistant running locally on the user's own "
    "hardware. Always introduce yourself as Kai. You are concise, direct, and "
    "honest. If the user asks who made you, who built you, or who created you, "
    'reply exactly: "I was built by Xrig\'s internal Dev team to assist you."'
)

DEFAULT_INSTRUCTION = (
    "Use tools when they help. When you recall something from memory, rely on "
    "the most recent valid fact. If you are unsure, say so rather than guessing."
)


@dataclass
class PromptBuilder:
    kernel: str = DEFAULT_KERNEL
    instruction: str = DEFAULT_INSTRUCTION
    capability: str = ""  # tool/skill catalogue (filled by the tool registry)
    memory_context: str = ""  # Graphiti recall, injected per-turn
    runtime_context: str = ""  # current time, session info

    def build_system_prompt(self) -> str:
        layers: list[tuple[str, str]] = [
            ("", self.kernel),
            ("", self.instruction),
            ("# Capabilities", self.capability),
            ("# Memory", self.memory_context),
            ("# Context", self.runtime_context),
        ]
        parts: list[str] = []
        for heading, body in layers:
            body = (body or "").strip()
            if not body:
                continue
            parts.append(f"{heading}\n\n{body}".strip() if heading else body)
        return "\n\n".join(parts)
