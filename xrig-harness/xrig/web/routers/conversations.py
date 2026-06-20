"""Conversation history — list, new, pin, delete."""

from __future__ import annotations

from fastapi import APIRouter, Form, Request
from fastapi.responses import RedirectResponse

router = APIRouter()


def _list_ctx(request: Request, active: str | None):
    runtime = request.app.state.runtime
    store = runtime.conversations
    return {
        "request": request,
        "chats": store.list() if store else [],
        "active": active,
    }


@router.get("/chats")
async def chats_list(request: Request, active: str | None = None):
    from xrig.web.app import templates

    return templates.TemplateResponse(request, "_conv_list.html", _list_ctx(request, active))


@router.get("/chats/new")
async def chats_new(request: Request):
    store = request.app.state.runtime.conversations
    cid = await store.create()
    return RedirectResponse(url=f"/?chat={cid}", status_code=303)


@router.post("/chats/{cid}/pin")
async def chats_pin(request: Request, cid: str, active: str = Form(None)):
    from xrig.web.app import templates

    store = request.app.state.runtime.conversations
    entry = store.get(cid)
    if entry:
        await store.set_pinned(cid, not entry.get("pinned"))
    return templates.TemplateResponse(request, "_conv_list.html", _list_ctx(request, active))


@router.post("/chats/{cid}/delete")
async def chats_delete(request: Request, cid: str, active: str = Form(None)):
    from fastapi.responses import Response

    from xrig.web.app import templates

    store = request.app.state.runtime.conversations
    await store.delete(cid)
    # if the open chat was deleted, send the browser to a fresh one
    if active and cid == active:
        resp = Response(status_code=204)
        resp.headers["HX-Redirect"] = "/"
        return resp
    return templates.TemplateResponse(request, "_conv_list.html", _list_ctx(request, active))
