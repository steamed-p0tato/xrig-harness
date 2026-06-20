"""LLM providers — OpenAI-compatible clients for llama.cpp and Ollama."""

from xrig.providers.base import OpenAIChatProvider, ProviderError
from xrig.providers.llama_cpp import LlamaCppProvider, LlamaError
from xrig.providers.ollama import OllamaProvider

__all__ = [
    "OpenAIChatProvider",
    "ProviderError",
    "LlamaCppProvider",
    "LlamaError",
    "OllamaProvider",
]
