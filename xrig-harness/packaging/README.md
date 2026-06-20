# Packaging — Linux AppImage

`build-appimage.sh` stages a relocatable CPython + the app's deps into an
`AppDir`, bundles `llama-server` (+ its ggml `.so` backends), and packs a single
`XrigHarness-x86_64.AppImage`.

```bash
# 1. Have a llama-server build in ~/.xrig-harness/bin (or set LLAMA_SRC=...)
# 2. Build:
bash packaging/build-appimage.sh
# → build/XrigHarness-x86_64.AppImage
```

## What ships vs. what downloads on first run

| Bundled in the AppImage | Fetched at runtime (into `~/.xrig-harness/`) |
|---|---|
| CPython + venv (fastapi, graphiti-core, fastembed, redislite, neonize…) | the GGUF model (6.7GB Gemma / your pick) via the GUI |
| `llama-server` + ggml `.so` backends | the fastembed BGE ONNX model (~130MB, `HF_HOME`) |
| HTMX/Jinja templates | the FalkorDB graph + recent buffer (created on use) |

The model is deliberately **not** bundled — it would bloat the AppImage past
practicality and users pick their own GGUF.

## Native-dependency notes (the tricky bits)

- **redislite** ships its own `redis-server` binary inside the wheel — relocates
  fine inside the AppImage; data goes to `~/.xrig-harness/memory/`.
- **neonize** embeds a compiled whatsmeow `.so`; it loads from the bundled
  site-packages, no system install needed.
- **fastembed/onnxruntime** carry manylinux `.so`s; keep them on
  `LD_LIBRARY_PATH` (handled by `AppRun`).
- **llama-server** uses `$ORIGIN` rpath, so its `.so` siblings must stay in the
  same dir (`usr/llama/`).

## Runtime layout (AppRun)

- `XRIG_LLAMA__SERVER_BINARY` auto-points at the bundled `llama-server`.
- `HF_HOME` is redirected into `~/.xrig-harness/hf-cache` (AppImage is read-only).
- No args → `serve` + open browser at `:18800`. Args pass through to the CLI
  (`./XrigHarness.AppImage agent -m "hi"`).

> Not yet executed in CI — this is the scripted recipe. Build on a glibc old
> enough (manylinux_2_28 / Ubuntu 22.04) for broad compatibility.
