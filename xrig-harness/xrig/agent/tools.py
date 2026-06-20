"""Tool registry. Tools are async callables exposed to the model as OpenAI
function specs. Each tool can be toggled on/off at runtime (e.g. from the GUI);
only enabled tools are advertised to the model and invocable.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from xrig.types import ToolSpec

ToolFn = Callable[[dict[str, Any]], Awaitable[str]]


@dataclass
class Tool:
    spec: ToolSpec
    fn: ToolFn
    enabled: bool = True


@dataclass
class ToolRegistry:
    _tools: dict[str, Tool] = field(default_factory=dict)

    def register(self, spec: ToolSpec, fn: ToolFn, enabled: bool = True) -> None:
        self._tools[spec.name] = Tool(spec=spec, fn=fn, enabled=enabled)

    def specs(self) -> list[ToolSpec]:
        """Only enabled tools are advertised to the model."""
        return [t.spec for t in self._tools.values() if t.enabled]

    def has(self, name: str) -> bool:
        return name in self._tools

    def list_all(self) -> list[Tool]:
        return list(self._tools.values())

    def set_enabled(self, name: str, enabled: bool) -> bool:
        tool = self._tools.get(name)
        if tool is None:
            return False
        tool.enabled = enabled
        return True

    async def invoke(self, name: str, arguments: dict[str, Any]) -> str:
        tool = self._tools.get(name)
        if tool is None:
            return f"error: unknown tool {name!r}"
        if not tool.enabled:
            return f"error: tool {name!r} is disabled"
        try:
            return await tool.fn(arguments)
        except Exception as exc:  # surfaced back to the model, not fatal
            return f"error: tool {name!r} failed: {exc}"

    def catalogue(self) -> str:
        enabled = [t for t in self._tools.values() if t.enabled]
        if not enabled:
            return ""
        lines = [f"- `{t.spec.name}`: {t.spec.description}" for t in enabled]
        return "Available tools:\n" + "\n".join(lines)
