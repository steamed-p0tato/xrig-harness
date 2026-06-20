"""Live check that the model invokes the new tools (filesystem + web)."""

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
    settings.ensure_dirs()
    (settings.workspace_dir / "welcome.txt").write_text(
        "XrigHarness workspace. The secret code is TANGERINE-42.", encoding="utf-8"
    )

    mgr = LlamaManager(settings.llama)
    print("starting llama-server…")
    if not (await mgr.load()).running:
        print("FAILED to start"); return
    print("healthy")

    provider = LlamaCppProvider(settings.llama)
    tools = ToolRegistry()
    register_default_tools(tools, memory=None, settings=settings)
    print("tools:", [s.name for s in tools.specs()])
    loop = AgentLoop(provider=provider, settings=settings.agent, tools=tools)

    prompts = [
        "List the files available in your workspace.",
        "Read the file welcome.txt and tell me the secret code.",
    ]
    try:
        for p in prompts:
            print(f"\n=== USER: {p}")
            called, text = [], ""
            async for ev in loop.converse(p, session_key="tooltest"):
                if ev["type"] == "tool":
                    called.append(ev["name"])
                    print(f"  >> TOOL: {ev['name']}({ev.get('args')})")
                elif ev["type"] == "token":
                    text = ev["text"]
            print(f"  ANSWER: {text.strip()[:200]}")
            print(f"  tools used: {called or 'none'}")
    finally:
        await provider.aclose()
        await mgr.stop()
        print("\nstopped.")


if __name__ == "__main__":
    asyncio.run(main())
