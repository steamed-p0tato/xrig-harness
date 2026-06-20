"""llama-server subprocess lifecycle manager.

Ports ``web/backend/api/llama.go``: discover GGUFs, validate, load (spawn the
server on the configured port), poll ``/health`` until ready, stop, and tail
logs. The "poll /health before declaring ready" behaviour is the fix the Go
side landed for the gateway auto-start race (GEMMA4 summary §9).
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from xrig.config import LlamaSettings


@dataclass
class LlamaStatus:
    running: bool = False
    pid: int | None = None
    model_file: str | None = None
    healthy: bool = False
    started_at: float | None = None
    last_error: str | None = None


@dataclass
class LlamaManager:
    settings: LlamaSettings
    _proc: asyncio.subprocess.Process | None = field(default=None, init=False)
    _model_file: str | None = field(default=None, init=False)
    _started_at: float | None = field(default=None, init=False)
    _logs: deque[str] = field(default_factory=lambda: deque(maxlen=500), init=False)
    _last_error: str | None = field(default=None, init=False)
    _log_task: asyncio.Task | None = field(default=None, init=False)

    # ------------------------------------------------------------- discovery
    def resolve_binary(self) -> str | None:
        if self.settings.server_binary and Path(self.settings.server_binary).exists():
            return self.settings.server_binary
        found = shutil.which("llama-server")
        if found:
            return found
        # XRIG_HOME/bin fallback (the split GGML_BACKEND_DL layout)
        from xrig.config import default_home

        candidate = default_home() / "bin" / "llama-server"
        return str(candidate) if candidate.exists() else None

    def list_ggufs(self, search_dirs: list[Path] | None = None) -> list[str]:
        from xrig.config import default_home

        dirs = search_dirs or [default_home() / "models"]
        out: list[str] = []
        for d in dirs:
            if d.is_dir():
                out.extend(str(p) for p in sorted(d.glob("**/*.gguf")))
        return out

    @staticmethod
    def validate_gguf(path: str) -> tuple[bool, str]:
        p = Path(path)
        if not p.is_file():
            return False, f"not found: {path}"
        if p.suffix != ".gguf":
            return False, "not a .gguf file"
        with contextlib.suppress(OSError):
            with p.open("rb") as fh:
                if fh.read(4) != b"GGUF":
                    return False, "missing GGUF magic header"
        return True, "ok"

    # ------------------------------------------------------------- lifecycle
    def _build_args(self, binary: str, model_file: str) -> list[str]:
        s = self.settings
        args = [
            binary,
            "--model", model_file,
            "--host", s.host,
            "--port", str(s.port),
            "--alias", s.alias,
            "--ctx-size", str(s.ctx_size),
            "--n-gpu-layers", str(s.n_gpu_layers),
            "--threads", str(s.threads),
            # --jinja makes llama-server use the model's own chat template, which
            # is required for it to emit OpenAI-style tool_calls in responses.
            "--jinja",
        ]
        # Extra-args sidecar file: one flag/token per line, '#' comments stripped.
        if s.extra_args_file and Path(s.extra_args_file).is_file():
            for raw in Path(s.extra_args_file).read_text(encoding="utf-8").splitlines():
                token = raw.split("#", 1)[0].strip()
                if token:
                    args.extend(token.split())
        return args

    async def load(self, model_file: str | None = None) -> LlamaStatus:
        target = model_file or self.settings.model_file
        if not target:
            self._last_error = "no model_file configured"
            return self.status()
        ok, msg = self.validate_gguf(target)
        if not ok:
            self._last_error = f"invalid model: {msg}"
            return self.status()

        binary = self.resolve_binary()
        if not binary:
            self._last_error = "llama-server binary not found (set XRIG_LLAMA__SERVER_BINARY)"
            return self.status()

        await self.stop()
        args = self._build_args(binary, target)
        try:
            self._proc = await asyncio.create_subprocess_exec(
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                # New session so we can kill the whole group (no orphaned VRAM).
                start_new_session=True,
            )
        except OSError as exc:
            self._last_error = f"spawn failed: {exc}"
            return self.status()

        self._model_file = target
        self._started_at = time.time()
        self._last_error = None
        self._log_task = asyncio.create_task(self._pump_logs())

        healthy = await self._wait_healthy(self.settings.health_timeout_s)
        if not healthy:
            self._last_error = "model failed to become healthy in time"
        return self.status()

    async def _pump_logs(self) -> None:
        assert self._proc and self._proc.stdout
        async for line in self._proc.stdout:
            self._logs.append(line.decode("utf-8", "replace").rstrip())

    async def _wait_healthy(self, timeout_s: float) -> bool:
        """Poll /health until 200 or timeout (the race fix)."""
        deadline = time.time() + timeout_s
        url = self.settings.base_url.rstrip("/").removesuffix("/v1") + "/health"
        async with httpx.AsyncClient(timeout=3.0) as client:
            while time.time() < deadline:
                if self._proc and self._proc.returncode is not None:
                    return False  # process died
                try:
                    if (await client.get(url)).status_code == 200:
                        return True
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.5)
        return False

    async def stop(self) -> None:
        proc = self._proc
        if proc is None or proc.returncode is not None:
            self._proc = None
            return
        with contextlib.suppress(ProcessLookupError, OSError):
            # Kill the whole session group (drops VRAM cleanly).
            os.killpg(os.getpgid(proc.pid), 15)
        try:
            await asyncio.wait_for(proc.wait(), timeout=10.0)
        except asyncio.TimeoutError:
            with contextlib.suppress(ProcessLookupError, OSError):
                os.killpg(os.getpgid(proc.pid), 9)
        if self._log_task:
            self._log_task.cancel()
        self._proc = None

    # ------------------------------------------------------------- introspect
    def status(self) -> LlamaStatus:
        running = self._proc is not None and self._proc.returncode is None
        return LlamaStatus(
            running=running,
            pid=self._proc.pid if running else None,
            model_file=self._model_file if running else None,
            healthy=running,  # refined by callers via provider.health()
            started_at=self._started_at,
            last_error=self._last_error,
        )

    def logs(self, tail: int = 100) -> list[str]:
        return list(self._logs)[-tail:]
