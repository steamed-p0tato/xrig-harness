"""Memory debug endpoint — inspect Graphiti recall + temporal stamps."""

from __future__ import annotations

from fastapi import APIRouter, Request

router = APIRouter()


@router.get("/memory/search")
async def memory_search(request: Request, q: str = "", session: str = "web"):
    runtime = request.app.state.runtime
    if runtime.memory is None:
        return {"enabled": False, "result": ""}
    result = await runtime.memory.recall(session, q)
    return {"enabled": True, "query": q, "session": session, "result": result}
