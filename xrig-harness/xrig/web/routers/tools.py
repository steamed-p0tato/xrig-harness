"""Tools page — live enable/disable of each agent tool."""

from __future__ import annotations

from fastapi import APIRouter, Form, Request

router = APIRouter()


def _rows(runtime):
    return [
        {"name": t.spec.name, "desc": t.spec.description, "enabled": t.enabled}
        for t in runtime.tools.list_all()
    ]


@router.get("/tools")
async def tools_page(request: Request):
    from xrig.web.app import templates

    runtime = request.app.state.runtime
    return templates.TemplateResponse(
        request, "tools.html", {"title": "Tools", "tools": _rows(runtime)}
    )


@router.post("/tools/toggle")
async def tools_toggle(request: Request, name: str = Form(...), enabled: str = Form("off")):
    from xrig.web.app import templates

    runtime = request.app.state.runtime
    runtime.tools.set_enabled(name, enabled == "on")
    tool = next((t for t in runtime.tools.list_all() if t.spec.name == name), None)
    return templates.TemplateResponse(
        request,
        "_tool_row.html",
        {
            "request": request,
            "t": {"name": name, "desc": tool.spec.description if tool else "", "enabled": tool.enabled if tool else False},
        },
    )
