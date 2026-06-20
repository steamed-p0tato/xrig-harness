"""Model management — pick the backend (llama.cpp or Ollama) and a model (HTMX)."""

from __future__ import annotations

from fastapi import APIRouter, Form, Request
from fastapi.responses import RedirectResponse

router = APIRouter()


async def _status_ctx(runtime) -> dict:
    """Provider-aware runtime status for _status.html."""
    if runtime.settings.provider == "ollama":
        healthy = await runtime.provider.health()
        return {
            "provider": "ollama",
            "running": healthy,
            "model_file": runtime.settings.ollama.model,
            "pid": None,
            "last_error": None if healthy
            else f"Ollama not reachable at {runtime.settings.ollama.base_url}",
        }
    st = runtime.llama.status()
    return {
        "provider": "llama_cpp",
        "running": st.running,
        "model_file": st.model_file,
        "pid": st.pid,
        "last_error": st.last_error,
    }


async def _ollama_models(runtime) -> list[str]:
    """Installed Ollama models, for the selector (empty if Ollama is down)."""
    from xrig.providers.ollama import OllamaProvider

    try:
        async with OllamaProvider(runtime.settings.ollama) as op:
            return await op.list_models()
    except Exception:
        return []


@router.get("/_rail")
async def rail_status(request: Request):
    from xrig.web.app import templates

    runtime = request.app.state.runtime
    return templates.TemplateResponse(
        request,
        "_rail.html",
        {
            "model_on": await runtime.llama_ready(),
            "memory_on": runtime.memory is not None,
        },
    )


@router.get("/models")
async def models_page(request: Request):
    from xrig.web.app import templates

    runtime = request.app.state.runtime
    return templates.TemplateResponse(
        request,
        "models.html",
        {
            "title": "Models",
            "ggufs": runtime.llama.list_ggufs(),
            "configured": runtime.settings.llama.model_file,
            "ollama_models": await _ollama_models(runtime),
            "ollama_model": runtime.settings.ollama.model,
            "ollama_base": runtime.settings.ollama.base_url,
            **await _status_ctx(runtime),
        },
    )


@router.get("/models/status")
async def models_status(request: Request):
    from xrig.web.app import templates

    runtime = request.app.state.runtime
    return templates.TemplateResponse(
        request, "_status.html", {"request": request, **await _status_ctx(runtime)}
    )


@router.post("/models/provider")
async def models_provider(request: Request, provider: str = Form(...)):
    runtime = request.app.state.runtime
    await runtime.use_provider(provider)
    return RedirectResponse("/models", status_code=303)


@router.post("/models/load")
async def models_load(request: Request, model_file: str = Form(...)):
    from xrig.web.app import templates

    runtime = request.app.state.runtime
    await runtime.llama.load(model_file)
    return templates.TemplateResponse(
        request, "_status.html", {"request": request, **await _status_ctx(runtime)}
    )


@router.post("/models/stop")
async def models_stop(request: Request):
    from xrig.web.app import templates

    runtime = request.app.state.runtime
    await runtime.llama.stop()
    return templates.TemplateResponse(
        request, "_status.html", {"request": request, **await _status_ctx(runtime)}
    )


@router.post("/models/ollama")
async def models_ollama(request: Request, model: str = Form(...)):
    runtime = request.app.state.runtime
    await runtime.set_ollama_model(model)
    return RedirectResponse("/models", status_code=303)
