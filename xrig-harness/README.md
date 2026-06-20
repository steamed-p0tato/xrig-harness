# XrigHarness (Python)

Pure-Python rewrite of the XrigHarness/picoclaw agent. Desktop/GUI target:
local **Gemma via llama.cpp**, **Graphiti** bi-temporal memory (FalkorDB Lite),
a **FastAPI + HTMX** web UI, and a **WhatsApp** channel.

> Replaces the Go product's keyword-only memory (Seahorse + flat `MEMORY.md`)
> with a temporal knowledge graph that supports point-in-time recall.

## Status

Milestone build. See `../.claude/plans/generic-bubbling-seal.md` for the plan.

- **M0** scaffold + llama provider/manager + `agent -m` one-shot ← _in progress_
- M1 Graphiti memory + agent loop + prompt
- M2 FastAPI + HTMX GUI
- M3 Telegram · M4 WhatsApp · M5 packaging

## Dev setup

```bash
uv sync --extra memory --extra channels   # or `uv sync` for the core only
uv run xrig-harness onboard               # writes ~/.xrig-harness/config.json
uv run xrig-harness agent -m "hello"      # needs a running llama-server
uv run pytest
```

Config lives at `~/.xrig-harness/config.json`; env overrides use the `XRIG_`
prefix (nested with `__`, e.g. `XRIG_LLAMA__PORT=18791`).

## Tools

The agent can call these (registered in `xrig/agent/native_tools.py`):

| Tool | Notes |
|---|---|
| `get_current_time` | deterministic clock |
| `calculator` | safe arithmetic + scientific eval (AST-walked whitelist, no `eval`) |
| `recall_memory` / `remember_fact` | search / write the Graphiti temporal memory (memory on) |
| `list_files` / `read_file` | **sandboxed** to the workspace dir (`~/.xrig-harness/workspace`); path traversal is refused |
| `web_fetch` / `web_search` | network; disable with `tools.web_enabled=false` |
| `run_shell` | **off by default.** Enable with `tools.shell_enabled=true`. Only `argv[0]` in `tools.shell_allowlist` runs, with **no shell interpretation** (no pipes/redirects/injection), a timeout, and cwd pinned to the workspace |

Tool calling needs `llama-server --jinja` (the manager adds it automatically).

