# XrigHarness (Python) — Code Review

_Read-only walkthrough. No source changes made. Test suite: **29 passed** (`uv run pytest`)._

## 1. What it is

A pure-Python rewrite of a Go agent product ("picoclaw"). A local-first AI agent:
local **Gemma via llama.cpp**, **Graphiti** bi-temporal memory on embedded FalkorDB,
a **FastAPI + HTMX** web GUI, and a **WhatsApp** channel. Milestone build (M0–M5).

## 2. Architecture

```
                 ┌─────────────────────── Runtime (one per process) ───────────────────────┐
   CLI (cli.py)  │  LlamaManager ── spawns ──> llama-server (subprocess)                    │
   Web (app.py)  │  LlamaCppProvider ── HTTP /v1 ──> llama-server                           │
   Channels      │  GraphitiMemory (FalkorDB + fastembed)   KnowledgeStore   ConversationStore │
                 │  ToolRegistry (toggleable)              active_kg: session -> kg slug    │
                 └──────────────────────────────────────────────────────────────────────────┘
                                         │ agent_loop()
                                         ▼
                         AgentLoop: assemble → call model → run tools → finalize
```

**Layering is clean.** A single `Runtime` (`web/runtime.py`) owns all long-lived objects
and is created in the FastAPI lifespan. Tools are a runtime-toggleable registry. Memory
degrades gracefully — if Graphiti fails to start, the app still boots with `memory=None`
and every consumer null-checks it.

### Module map

| Area | File | Role |
|---|---|---|
| Config | `config.py` | Pydantic-settings; precedence init > env (`XRIG_`, `__` nested) > `config.json` > defaults |
| Types | `types.py` | `Message`/`ToolCall`/`ToolSpec`/`Completion` + OpenAI serialization |
| Provider | `providers/llama_cpp.py` | Async OpenAI-compatible client; `complete` (tools) + `stream` (SSE) |
| Manager | `services/llama_manager.py` | GGUF discovery/validate, spawn, poll `/health`, kill process group |
| Loop | `agent/loop.py` | `run_turn` (one-shot), `converse` (tool-aware WS), `stream_turn` (token stream) |
| Prompt | `agent/prompt.py` | 5-layer system prompt (kernel/instruction/capability/memory/context) |
| Tools | `agent/native_tools.py` | clock, memory, sandboxed FS, web, gated shell, KG search |
| Memory | `memory/graphiti_memory.py` | Graphiti episodes; bi-temporal recall (RRF fusion, no cloud reranker) |
| Recent buffer | `memory/recent_buffer.py` | Flat per-session JSON ring buffer, separate from the graph |
| Embedder | `memory/embedder.py` | fastembed (ONNX/CPU) implementing Graphiti's `EmbedderClient` |
| Knowledge | `knowledge/store.py`, `extract.py` | upload → extract → chunk → ingest as a Graphiti group |
| Conversations | `conversations.py` | per-chat transcript + registry; chat id == memory group_id |
| Web | `web/app.py`, `web/routers/*` | HTMX GUI + chat WebSocket + model/tool/KG/channel control |
| Channels | `channels/whatsapp.py` | neonize/whatsmeow QR bridge, self-chat only |

### Key data flows

- **Session key == memory group.** Conversation id (`chat_<hex>`), WhatsApp chat
  (`whatsapp_<user>`), or `local`/`web`. Each gets its own Graphiti group and recent buffer.
  Knowledge graphs are separate groups (`kg_<slug>`). Sanitization to alphanumeric/`-`/`_`
  is applied consistently (`conversations._new_id`, `channels/base.session_key`,
  `recent_buffer._path`).
- **Per-turn:** recall memory + active KG → build layered prompt → prepend recent buffer →
  call model → run any tool calls (bounded loop) → ingest exchange. Graphiti ingest is
  fired-and-forget in the chat paths because CPU extraction is ~90s.
- **Tool turn-context:** tools get only JSON args, so the session is threaded via a
  `ContextVar` (`agent/context_vars.py`) the loop sets before invoking tools.

## 3. Findings

### Security

**S1 — `run_shell` sandbox is weaker than documented (highest concern).**
- **Default mismatch:** `config.py:96` sets `shell_enabled = True` (on by default), but
  `README.md:41` states it is **"off by default."** The in-code docstring (`config.py:94`)
  also says "ON by default" — so the README is the outlier and is wrong.
- **Allowlist escape:** the loop only checks `argv[0]` (`native_tools.py:272`). The default
  allowlist includes `find` (`config.py:99`), and `find . -exec <cmd> {} \;` passes the
  check yet runs **arbitrary commands** — defeating the allowlist entirely.
- **Workspace not enforced for shell:** `cwd` is pinned to the workspace, but `cat`, `grep`,
  `head`, `tail`, `find` all accept **absolute paths** (`cat /etc/passwd`). So unlike
  `read_file`/`list_files` — which correctly resolve and contain paths via `_resolve`
  (`native_tools.py:126`) — `run_shell` can read/traverse outside the workspace. The
  README's "cwd pinned to the workspace" wording implies a containment that doesn't exist.

  _Mitigations already present:_ no shell interpretation (`shlex.split`, no pipes/redirects),
  a timeout, and output truncation. Those are good; the gap is allowlist semantics + path scope.

**S2 — `web_fetch` has no SSRF guard.** `native_tools.py:190` fetches any `http(s)` URL with
`follow_redirects=True` and no block on loopback / link-local / metadata
(`127.0.0.1`, `169.254.169.254`, `::1`, internal hostnames). The agent can be steered into
the local `llama-server` or a cloud metadata endpoint. Lower severity for a local-first app,
but real — and redirects can turn a benign URL into an internal one.

### Correctness

**C1 — `run_turn` can return empty text.** `agent/loop.py:98` — if the model still requests
tools when `max_tool_iterations` is exhausted, the `while` exits with `final_text = ""`. The
last assistant message's content (if any) is discarded. A fallback to the last non-empty
assistant content would be more robust. (`converse` has the same shape but yields tokens as
they arrive, so it's less visible there.)

**C2 — assistant text emitted alongside tool calls is dropped.** In both `run_turn` and
`converse`, when a completion has *both* `content` and `tool_calls`, the content is appended
to history but never surfaced to the user (final_text/token is only set on the no-tool-call
branch). Gemma rarely does this, but it's a latent gap.

**C3 — `stream_turn` doesn't set `current_session`.** Unlike `run_turn`/`converse`
(`loop.py:75,148`). Harmless today because `stream_turn` runs no tools, but it's an
inconsistency that would bite if tools were ever added to that path.

### Minor / style

- **M1 — README tool table is stale** vs. `config.py` defaults (the `run_shell` "off"
  claim in S1). Worth a single doc fix.
- **M2 — `_sent_ids` "keep last 100" is meaningless ordering.** `channels/whatsapp.py:96`
  does `set(list(self._sent_ids)[-100:])` — a `set` has no order, so this bounds the size
  but evicts arbitrary ids. Functionally fine (it's only loop-echo suppression), just not
  what the comment implies.
- **M3 — monkeypatched private hook.** `channels/whatsapp.py:104` sets `client.event._qr`,
  a neonize internal. Acknowledged in comments; fragile across neonize upgrades.
- **M4 — import placement.** `agent/loop.py` defines `_fire_and_forget` and module globals
  (lines 22–28) *before* the block of `from xrig...` imports (line 30+). Works, but reads oddly.
- **M5 — `complete()` token usage isn't captured on the streaming path** (`provider.stream`),
  so `stream_turn` reports no token counts. Expected given SSE, but worth noting for metering.

## 4. Strengths

- **Graceful degradation** everywhere memory/knowledge/channels can fail (`runtime.start`,
  `app.lifespan`, `channel start`/`stop` all catch and continue).
- **Filesystem tools are genuinely sandboxed** via `.resolve()` + parent check — symlink-safe.
- **Process hygiene** in `LlamaManager`: `start_new_session=True` + `killpg` so VRAM is
  released cleanly; `/health` polling fixes the documented auto-start race.
- **Memory design** correctly separates a cheap, instant recent-buffer from the slow graph,
  and fires graph ingest in the background so chat latency isn't gated on ~90s CPU extraction.
- **`GraphitiMemory.close()`** carefully forces an RDB `SAVE` and reaps the redislite
  subprocess — addressing a real redislite teardown leak.
- **Tests** cover tools, agent loop, web, knowledge, memory, conversations, and the provider
  (29 tests, fast, respx-mocked).

## 5. Suggested priority (if/when changes are wanted)

1. **S1** — reconcile the `run_shell` default, drop `find` from the default allowlist (or
   reject `-exec`/absolute-path args), and fix the README wording.
2. **S2** — add an SSRF denylist (resolve host, reject private/loopback/link-local) to `web_fetch`.
3. **C1** — fall back to the last assistant content when the tool-iteration budget is hit.
4. **M1** — sync the README tool table with actual defaults.
