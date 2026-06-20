"""Chat page + streaming WebSocket (with /knowledge command handling)."""

from __future__ import annotations

from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect

router = APIRouter()


@router.get("/")
async def index(request: Request):
    from xrig.web.app import templates

    runtime = request.app.state.runtime
    store = runtime.conversations
    cid = request.query_params.get("chat")
    if not cid or not store.exists(cid):
        chats = store.list()
        cid = chats[0]["id"] if chats else await store.create()
    return templates.TemplateResponse(
        request,
        "chat.html",
        {
            "title": "Chat",
            "active_chat": cid,
            "messages": store.messages(cid),
        },
    )


# How a user triggers each tool in plain chat (the spec descriptions are
# model-facing; these are user-facing usage hints).
_USAGE = {
    "get_current_time": "“what time is it?” · “what's today's date?”",
    "calculator": "“what's (800-600)/2?” — exact math (arithmetic + scientific)",
    "recall_memory": "“what did I tell you about my laptop?” — pulls from long-term memory",
    "remember_fact": "“remember that I prefer dark mode” — saves a durable fact",
    "search_knowledge": "select a graph (dropdown or /knowledge), then ask about that document",
    "list_files": "“what files are in your workspace?” (~/.xrig-harness/workspace)",
    "read_file": "“read notes.txt” — reads a file from the workspace",
    "web_fetch": "“fetch https://example.com” · “what's on <url>?”",
    "web_search": "“search the web for …” · “look up …”",
    "run_shell": "“run ls -la” — allow-listed commands only, no pipes/redirects",
}


async def _handle_command(ws: WebSocket, runtime, session: str, text: str) -> bool:
    """Handle chat slash-commands. Returns True if the message was a command."""
    # /tools_help (detailed) must be checked before /tools (prefix).
    if text.startswith("/tools_help") or text.startswith("/help"):
        tools = [
            {
                "name": t.spec.name,
                "desc": t.spec.description,
                "usage": _USAGE.get(t.spec.name, ""),
                "enabled": t.enabled,
            }
            for t in runtime.tools.list_all()
        ]
        await ws.send_json({"type": "tools", "detailed": True, "tools": tools})
        return True

    if text.startswith("/tools"):
        tools = [
            {"name": t.spec.name, "desc": t.spec.description, "enabled": t.enabled}
            for t in runtime.tools.list_all()
        ]
        await ws.send_json({"type": "tools", "tools": tools})
        return True

    if not text.startswith("/knowledge"):
        return False

    store = runtime.knowledge
    if store is None:
        await ws.send_json({"type": "system", "text": "Knowledge graphs are unavailable (memory off)."})
        return True

    parts = text.split()
    sub = parts[1] if len(parts) > 1 else ""

    if sub == "use" and len(parts) >= 3:
        slug = parts[2]
        kg = store.get(slug)
        if kg and kg.get("status") == "ready":
            runtime.active_kg[session] = slug
            await ws.send_json({"type": "system", "text": f"Now chatting with knowledge graph «{kg['name']}». Ask away."})
        else:
            await ws.send_json({"type": "system", "text": f"'{slug}' isn't ready yet."})
        return True

    if sub in ("none", "off", "clear"):
        runtime.active_kg.pop(session, None)
        await ws.send_json({"type": "system", "text": "Knowledge graph deselected."})
        return True

    # default: list available graphs as selectable chips
    kgs = [
        {"slug": k["slug"], "name": k["name"], "status": k["status"], "ready": k["status"] == "ready"}
        for k in store.list_kgs()
    ]
    await ws.send_json(
        {"type": "knowledge", "kgs": kgs, "active": runtime.active_kg.get(session)}
    )
    return True


@router.websocket("/ws/chat")
async def ws_chat(ws: WebSocket):
    await ws.accept()
    runtime = ws.app.state.runtime
    try:
        while True:
            data = await ws.receive_json()
            text = (data.get("message") or "").strip()
            session = data.get("session") or "web"
            if not text:
                continue

            if text.startswith("/") and await _handle_command(ws, runtime, session, text):
                continue

            if not await runtime.llama_ready():
                await ws.send_json(
                    {"type": "error", "message": "llama-server not loaded — load a model first."}
                )
                continue

            if runtime.conversations and runtime.conversations.exists(session):
                await runtime.conversations.append(session, "user", text)

            await ws.send_json({"type": "start"})
            loop = runtime.agent_loop()
            assistant_text = ""
            try:
                async for ev in loop.converse(text, session_key=session):
                    await ws.send_json(ev)
                    if ev.get("type") == "token":
                        assistant_text += ev["text"]
                await ws.send_json({"type": "end"})
                if runtime.conversations and assistant_text:
                    await runtime.conversations.append(session, "assistant", assistant_text)
            except Exception as exc:  # surface model errors to the UI
                await ws.send_json({"type": "error", "message": str(exc)})
    except WebSocketDisconnect:
        return
