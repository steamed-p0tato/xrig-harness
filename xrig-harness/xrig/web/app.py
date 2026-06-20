"""FastAPI application: HTMX GUI + chat WebSocket + model management.

Collapses the Go three-process model into one app process (the llama-server
subprocess is the only sibling). Lifespan starts the shared Runtime.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from xrig.config import get_settings
from xrig.web.runtime import Runtime

log = logging.getLogger("xrig.web")

_HERE = Path(__file__).parent
templates = Jinja2Templates(directory=str(_HERE / "templates"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    runtime = Runtime(settings)
    await runtime.start()
    app.state.runtime = runtime

    from xrig.channels.manager import ChannelManager

    channels = ChannelManager(runtime)
    try:
        await channels.start()
    except Exception as exc:  # a bad channel token shouldn't down the web app
        log.warning("channel startup error: %s", exc)
    app.state.channels = channels

    log.info("xrig-harness web up on %s:%s", settings.web.host, settings.web.port)
    try:
        yield
    finally:
        await channels.stop()
        await runtime.stop()


def create_app() -> FastAPI:
    app = FastAPI(title="XrigHarness", lifespan=lifespan)
    static_dir = _HERE / "static"
    static_dir.mkdir(exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    from xrig.web.routers import (
        channels,
        chat,
        conversations,
        knowledge,
        memory,
        models,
        tools,
    )

    app.include_router(chat.router)
    app.include_router(models.router)
    app.include_router(memory.router)
    app.include_router(channels.router)
    app.include_router(tools.router)
    app.include_router(knowledge.router)
    app.include_router(conversations.router)
    return app


app = create_app()
