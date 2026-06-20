"""Prove tool calling works against the real local model.

Starts llama-server (now with --jinja), registers the default tools, then asks a
question that should trigger `get_current_time` and reports whether the model
actually emitted a tool call and used the result.

Run: uv run python scripts/validate_tools.py
"""

from __future__ import annotations

import asyncio

from xrig.agent.loop import AgentLoop
from xrig.agent.native_tools import register_default_tools
from xrig.agent.tools import ToolRegistry
from xrig.config import get_settings
from xrig.providers.llama_cpp import LlamaCppProvider
from xrig.services.llama_manager import LlamaManager


async def main() -> None:
    settings = get_settings()
    mgr = LlamaManager(settings.llama)
    print("starting llama-server (--jinja for tool calls)…")
    status = await mgr.load()
    if not status.running:
        print("FAILED:", status.last_error)
        for ln in mgr.logs(30):
            print("  ", ln)
        return
    print(f"healthy (pid {status.pid})")

    provider = LlamaCppProvider(settings.llama)
    tools = ToolRegistry()
    register_default_tools(tools, memory=None)
    print("registered tools:", [s.name for s in tools.specs()])

    loop = AgentLoop(provider=provider, settings=settings.agent, tools=tools)
    try:
        for prompt in ["What time is it right now?", "Hi, who are you?"]:
            print(f"\n=== USER: {prompt}")
            called = []
            text = ""
            async for ev in loop.converse(prompt, session_key="tooltest"):
                if ev["type"] == "tool":
                    called.append(ev["name"])
                    print(f"  >> MODEL CALLED TOOL: {ev['name']}({ev.get('args')})")
                elif ev["type"] == "token":
                    text = ev["text"]
            print(f"  ANSWER: {text.strip()[:200]}")
            print(f"  tools used: {called or 'none'}")
    finally:
        await provider.aclose()
        await mgr.stop()
        print("\nstopped llama-server.")


if __name__ == "__main__":
    asyncio.run(main())
