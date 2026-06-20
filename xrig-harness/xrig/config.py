"""Configuration for XrigHarness.

Mirrors the Go product's conventions: ``XRIG_`` env prefix and a
``~/.xrig-harness/`` home directory holding ``config.json``. Precedence
(highest first): environment variables → ``config.json`` → defaults.

Nested settings use a ``__`` delimiter, e.g. ``XRIG_LLAMA__PORT=18791``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from pydantic import BaseModel, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)


def default_home() -> Path:
    """Resolve XRIG home without constructing Settings (avoids a chicken/egg
    with the JSON config source, which needs the path up front)."""
    env = os.environ.get("XRIG_HOME")
    return Path(env).expanduser() if env else Path.home() / ".xrig-harness"


class LlamaSettings(BaseModel):
    """llama.cpp / llama-server connection + subprocess management."""

    base_url: str = "http://127.0.0.1:18791/v1"
    host: str = "127.0.0.1"
    port: int = 18791
    # Path to the user's GGUF (the Go product's ModelConfig.ModelFile).
    model_file: str | None = None
    alias: str = "default"
    # llama-server binary; resolved from PATH or XRIG_HOME/bin if unset.
    server_binary: str | None = None
    ctx_size: int = 8192
    n_gpu_layers: int = 999
    threads: int = 8
    # Sidecar extra-args file (the wrapper pattern from the Go build).
    extra_args_file: str | None = None
    request_timeout_s: float = 120.0
    health_timeout_s: float = 60.0


class OllamaSettings(BaseModel):
    """Local Ollama server (OpenAI-compatible endpoint at /v1).

    Ollama manages its own process and loads models on demand, so there is no
    subprocess to spawn — selecting a model just sets ``model``.
    """

    base_url: str = "http://127.0.0.1:11434/v1"
    model: str = "llama3.2"
    request_timeout_s: float = 120.0
    # Many Ollama models are "thinking" models that emit chain-of-thought before
    # the answer; on a small token budget that can swallow the whole reply and
    # leave `content` empty. "none" disables thinking so the model answers
    # directly. Set to "low"/"medium"/"high" (or "" to omit) to re-enable it.
    reasoning_effort: str = "none"


class MemorySettings(BaseModel):
    """Graphiti temporal-memory backend."""

    enabled: bool = True
    # FalkorDB Lite is file-based; falls back to a FalkorDB server URL.
    falkordb_path: str | None = None  # defaults to <home>/memory/graph
    falkordb_url: str | None = None  # e.g. "falkor://127.0.0.1:6379" (Docker fallback)
    database: str = "xrig"
    # Local ONNX embedder (fastembed) — avoids a 2nd llama-server.
    embedder_model: str = "BAAI/bge-small-en-v1.5"
    # Graphiti extraction structured-output mode. "json_schema" makes llama.cpp
    # grammar-constrain output to the schema (reliable); "json_object" only
    # forces "some JSON" and lets the model echo the schema instead of an
    # instance — which breaks edge/contradiction resolution.
    structured_output_mode: str = "json_schema"
    # Number of recent turns kept in the live working buffer (not Graphiti).
    recent_buffer_turns: int = 12
    search_limit: int = 8


class WebSettings(BaseModel):
    host: str = "127.0.0.1"
    port: int = 18800
    # Session-cookie signing secret; generated into config.json on first run.
    secret_key: str | None = None


class WhatsAppSettings(BaseModel):
    enabled: bool = False
    # neonize session db lives under <home>/whatsapp/
    session_dir: str | None = None


class ChannelSettings(BaseModel):
    whatsapp: WhatsAppSettings = Field(default_factory=WhatsAppSettings)


class ToolSettings(BaseModel):
    # Filesystem tools are sandboxed to this dir (default <home>/workspace).
    workspace_dir: str | None = None
    web_enabled: bool = True
    web_timeout_s: float = 15.0
    # run_shell is ON by default (toggle live in the GUI). Even enabled, only
    # argv[0] in the allowlist runs, with no shell interpretation (no
    # pipes/redirects/injection), a timeout, and cwd pinned to the workspace.
    shell_enabled: bool = True
    shell_allowlist: list[str] = Field(
        default_factory=lambda: [
            "ls", "cat", "pwd", "echo", "date", "whoami", "uname",
            "df", "free", "head", "tail", "wc", "grep", "find", "ps",
        ]
    )
    shell_timeout_s: float = 15.0
    max_output_chars: int = 8000


class AgentSettings(BaseModel):
    name: str = "xrig"
    system_prompt: str | None = None  # override the default kernel layer
    max_tokens: int = 4096
    temperature: float = 0.7
    max_tool_iterations: int = 8


class JsonConfigSource(PydanticBaseSettingsSource):
    """Loads ``<home>/config.json`` as a settings source."""

    def __init__(self, settings_cls: type[BaseSettings], path: Path):
        super().__init__(settings_cls)
        self._path = path

    def get_field_value(self, field, field_name):  # pragma: no cover - unused
        return None, field_name, False

    def __call__(self) -> dict:
        if not self._path.is_file():
            return {}
        try:
            return json.loads(self._path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="XRIG_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    home: Path = Field(default_factory=default_home)
    # Active LLM backend: "llama_cpp" (managed subprocess) or "ollama".
    provider: str = "llama_cpp"
    llama: LlamaSettings = Field(default_factory=LlamaSettings)
    ollama: OllamaSettings = Field(default_factory=OllamaSettings)
    memory: MemorySettings = Field(default_factory=MemorySettings)
    web: WebSettings = Field(default_factory=WebSettings)
    channels: ChannelSettings = Field(default_factory=ChannelSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    tools: ToolSettings = Field(default_factory=ToolSettings)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls,
        init_settings,
        env_settings,
        dotenv_settings,
        file_secret_settings,
    ):
        # Precedence: init > env > json file > defaults.
        json_source = JsonConfigSource(settings_cls, default_home() / "config.json")
        return (init_settings, env_settings, json_source)

    @property
    def config_path(self) -> Path:
        return self.home / "config.json"

    @property
    def memory_dir(self) -> Path:
        return self.home / "memory"

    @property
    def bin_dir(self) -> Path:
        return self.home / "bin"

    @property
    def workspace_dir(self) -> Path:
        if self.tools.workspace_dir:
            return Path(self.tools.workspace_dir).expanduser()
        return self.home / "workspace"

    def ensure_dirs(self) -> None:
        for p in (self.home, self.memory_dir, self.bin_dir, self.workspace_dir):
            p.mkdir(parents=True, exist_ok=True)

    def save(self) -> None:
        """Persist the current settings to config.json (e.g. after the GUI
        changes the active provider or model)."""
        self.ensure_dirs()
        self.config_path.write_text(
            json.dumps(self.model_dump(mode="json"), indent=2), encoding="utf-8"
        )

    def resolved_falkordb_path(self) -> str:
        return self.memory.falkordb_path or str(self.memory_dir / "graph")


_settings: Settings | None = None


def get_settings(reload: bool = False) -> Settings:
    """Process-wide settings singleton."""
    global _settings
    if _settings is None or reload:
        _settings = Settings()
    return _settings
