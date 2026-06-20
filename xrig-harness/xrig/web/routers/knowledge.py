"""Knowledge-graph upload + build, and the listing the chat /knowledge uses."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, File, Request, UploadFile

router = APIRouter()

# keep references to background build tasks so they aren't GC'd
_BUILDS: set[asyncio.Task] = set()


@router.get("/knowledge")
async def knowledge_page(request: Request):
    from xrig.web.app import templates

    runtime = request.app.state.runtime
    return templates.TemplateResponse(
        request,
        "knowledge.html",
        {
            "title": "Knowledge",
            "kgs": runtime.knowledge.list_kgs() if runtime.knowledge else [],
            "memory_on": runtime.memory is not None,
        },
    )


@router.get("/knowledge/options")
async def knowledge_options(request: Request, session: str = "web"):
    """JSON for the in-chat knowledge selector."""
    runtime = request.app.state.runtime
    kgs = runtime.knowledge.list_kgs() if runtime.knowledge else []
    return {
        "active": runtime.active_kg.get(session),
        "kgs": [
            {"slug": k["slug"], "name": k["name"]}
            for k in kgs
            if k["status"] == "ready"
        ],
    }


@router.get("/knowledge/list")
async def knowledge_list(request: Request):
    from xrig.web.app import templates

    runtime = request.app.state.runtime
    return templates.TemplateResponse(
        request,
        "_kg_list.html",
        {"request": request, "kgs": runtime.knowledge.list_kgs() if runtime.knowledge else []},
    )


def _flatten(relpath: str) -> str:
    rel = (relpath or "file").replace("\\", "/")
    parts = [p for p in rel.split("/") if p and p not in ("..", ".")]
    return "_".join(parts) or "file"


@router.post("/knowledge/upload")
async def knowledge_upload(request: Request, files: list[UploadFile] = File(...)):
    from xrig.web.app import templates

    runtime = request.app.state.runtime
    store = runtime.knowledge
    ctx = {"request": request, "kgs": store.list_kgs() if store else []}

    if store is None or runtime.memory is None:
        ctx["error"] = "Memory backend is off — knowledge graphs need it enabled."
        return templates.TemplateResponse(request, "_kg_list.html", ctx)
    if not files:
        ctx["error"] = "No files selected."
        return templates.TemplateResponse(request, "_kg_list.html", ctx)

    rels = [(f.filename or "file").replace("\\", "/") for f in files]
    if len(files) > 1:
        # folder upload: name from the common top directory
        top = rels[0].split("/")[0]
        name = top if "/" in rels[0] else "folder"
        source = f"{name}/ ({len(files)} files)"
    else:
        name = rels[0].rsplit("/", 1)[-1].rsplit(".", 1)[0]
        source = rels[0].rsplit("/", 1)[-1]

    slug = await store.create(name, source)
    dest_dir = store.uploads / slug
    dest_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for f, rel in zip(files, rels):
        p = dest_dir / _flatten(rel)
        p.write_bytes(await f.read())
        paths.append(p)

    task = asyncio.create_task(store.build(slug, paths))
    _BUILDS.add(task)
    task.add_done_callback(_BUILDS.discard)

    ctx["kgs"] = store.list_kgs()
    return templates.TemplateResponse(request, "_kg_list.html", ctx)
