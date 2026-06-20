"""``xrig-harness`` command-line entrypoint."""

from __future__ import annotations

import asyncio

import typer

from xrig import __version__
from xrig.config import get_settings

app = typer.Typer(
    name="xrig-harness",
    help="Local AI agent with Graphiti temporal memory.",
    no_args_is_help=True,
    add_completion=False,
)


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo(f"xrig-harness {__version__}")


@app.command()
def onboard() -> None:
    """Create ~/.xrig-harness/ and write a default config.json."""
    import json

    settings = get_settings()
    settings.ensure_dirs()
    if not settings.config_path.exists():
        settings.config_path.write_text(
            json.dumps(settings.model_dump(mode="json"), indent=2), encoding="utf-8"
        )
        typer.echo(f"Wrote {settings.config_path}")
    else:
        typer.echo(f"Config already exists at {settings.config_path}")
    typer.echo(f"Home: {settings.home}")


@app.command()
def agent(
    message: str = typer.Option(..., "-m", "--message", help="One-shot user message"),
    session: str = typer.Option("local", "--session", help="Session key"),
    memory: bool = typer.Option(
        False, "--memory/--no-memory", help="Attach Graphiti temporal memory"
    ),
) -> None:
    """One-shot agent turn against the local llama-server (no REPL)."""

    async def _run() -> None:
        from xrig.agent.loop import AgentLoop
        from xrig.agent.native_tools import register_default_tools
        from xrig.agent.tools import ToolRegistry
        from xrig.providers.llama_cpp import LlamaCppProvider

        settings = get_settings()
        mem = None
        async with LlamaCppProvider(settings.llama) as provider:
            if not await provider.health():
                typer.secho(
                    f"llama-server not reachable at {settings.llama.base_url} "
                    "(start it or run `xrig-harness serve` and load a model).",
                    fg=typer.colors.RED,
                )
                raise typer.Exit(code=1)
            if memory:
                from xrig.memory.graphiti_memory import GraphitiMemory

                mem = GraphitiMemory(settings)
                await mem.start()
            try:
                tools = ToolRegistry()
                register_default_tools(tools, mem, settings)
                loop = AgentLoop(
                    provider=provider, settings=settings.agent, tools=tools, memory=mem
                )
                result = await loop.run_turn(message, session_key=session)
                typer.echo(result.text)
            finally:
                if mem is not None:
                    await mem.close()

    asyncio.run(_run())


@app.command()
def serve(
    host: str = typer.Option(None, help="Override web host"),
    port: int = typer.Option(None, help="Override web port"),
) -> None:
    """Run the FastAPI web app (GUI + agent + channels)."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "xrig.web.app:app",
        host=host or settings.web.host,
        port=port or settings.web.port,
        log_level="info",
    )


if __name__ == "__main__":
    app()
