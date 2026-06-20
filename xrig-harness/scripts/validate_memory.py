"""End-to-end temporal-memory validation against a real local llama-server.

Proves the M0+M1 loop on Linux/CPU:
  1. LlamaManager spawns llama-server and waits for /health.
  2. GraphitiMemory ingests turns as episodes (local Gemma/Qwen extracts facts).
  3. A *superseded* fact is introduced, then recall is queried to show Graphiti's
     bi-temporal behaviour (latest fact wins; old one marked superseded).

Run: uv run python scripts/validate_memory.py
"""

from __future__ import annotations

import asyncio
import time

from xrig.config import get_settings
from xrig.memory.graphiti_memory import GraphitiMemory
from xrig.providers.llama_cpp import LlamaCppProvider
from xrig.services.llama_manager import LlamaManager
from xrig.types import Message


async def main() -> None:
    settings = get_settings()
    print(f"model: {settings.llama.model_file}")
    print(f"binary: {settings.llama.server_binary}")

    mgr = LlamaManager(settings.llama)
    print("starting llama-server (CPU)…")
    t0 = time.time()
    status = await mgr.load()
    if not status.running:
        print("FAILED to start llama-server:", status.last_error)
        for ln in mgr.logs(40):
            print("  ", ln)
        return
    print(f"llama-server healthy in {time.time()-t0:.1f}s (pid {status.pid})")

    provider = LlamaCppProvider(settings.llama)
    try:
        # sanity: a plain completion
        c = await provider.complete([Message(role="user", content="Say 'ready' and nothing else.")])
        print("model says:", c.content.strip()[:80])

        mem = GraphitiMemory(settings)
        print("starting Graphiti memory…")
        await mem.start()

        session = "validate"
        turns = [
            ("My name is Ari and I work on the XrigHarness project.",
             "Nice to meet you, Ari!"),
            ("I use a Framework 13 laptop for development.",
             "The Framework 13 is a great repairable laptop."),
            ("Actually I just switched from the Framework to a ThinkPad X1 Carbon.",
             "Got it — noting you now use a ThinkPad X1 Carbon."),
        ]
        for i, (u, a) in enumerate(turns, 1):
            print(f"\n[ingest {i}/{len(turns)}] {u!r}")
            t = time.time()
            await mem.ingest(session, [
                Message(role="user", content=u),
                Message(role="assistant", content=a),
            ])
            print(f"  episode added in {time.time()-t:.1f}s")

        for q in ["What laptop does Ari use?", "What is Ari working on?"]:
            print(f"\n[recall] {q!r}")
            t = time.time()
            out = await mem.recall(session, q)
            print(f"  ({time.time()-t:.1f}s)")
            print(out or "  (no facts recalled)")

        await mem.close()
    finally:
        await provider.aclose()
        await mgr.stop()
        print("\nstopped llama-server.")


if __name__ == "__main__":
    asyncio.run(main())
