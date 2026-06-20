"""Probe the persisted Graphiti graph (no LLM needed — recall uses the embedder
+ BM25 + graph traversal). Characterises what survived extraction.
"""

import asyncio

from xrig.config import get_settings
from xrig.memory.graphiti_memory import GraphitiMemory


async def main():
    mem = GraphitiMemory(get_settings())
    await mem.start()
    g = mem._graphiti
    # Count all entity edges (facts) in the graph, regardless of query.
    from graphiti_core.edges import EntityEdge

    try:
        edges = await EntityEdge.get_by_group_ids(g.driver, ["validate"])
        print(f"total fact edges in 'validate' group: {len(edges)}")
        for e in edges:
            va = getattr(e, "valid_at", None)
            inv = getattr(e, "invalid_at", None)
            print(f"  - {e.fact!r}  valid_at={va} invalid_at={inv}")
    except Exception as exc:
        print("edge dump failed:", exc)

    for q in ["ThinkPad", "Framework laptop", "XrigHarness project", "What laptop does Ari use now?"]:
        out = await mem.recall("validate", q)
        print(f"\n[recall {q!r}]\n{out or '  (nothing)'}")
    await mem.close()


asyncio.run(main())
