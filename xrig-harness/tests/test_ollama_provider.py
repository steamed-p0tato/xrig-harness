import httpx
import pytest
import respx

from xrig.providers.base import ProviderError
from xrig.providers.ollama import OllamaProvider
from xrig.types import Message


@pytest.mark.asyncio
@respx.mock
async def test_complete_plain(ollama_settings):
    respx.post("http://test-ollama:11434/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "hi from ollama"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 4},
            },
        )
    )
    async with OllamaProvider(ollama_settings) as p:
        c = await p.complete([Message(role="user", content="hi")])
    assert c.content == "hi from ollama"
    assert c.completion_tokens == 4


@pytest.mark.asyncio
@respx.mock
async def test_health_and_list_models(ollama_settings):
    respx.get("http://test-ollama:11434/api/tags").mock(
        return_value=httpx.Response(
            200, json={"models": [{"name": "llama3.2:latest"}, {"name": "qwen2.5"}]}
        )
    )
    async with OllamaProvider(ollama_settings) as p:
        assert await p.health() is True
        assert await p.list_models() == ["llama3.2:latest", "qwen2.5"]


@pytest.mark.asyncio
@respx.mock
async def test_thinking_model_empty_content_falls_back_to_reasoning(ollama_settings):
    # Thinking model: answer routed into `reasoning`, content empty → no silent chat.
    respx.post("http://test-ollama:11434/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "", "reasoning": "Let me think… The answer is 42."},
                        "finish_reason": "stop",
                    }
                ]
            },
        )
    )
    async with OllamaProvider(ollama_settings) as p:
        c = await p.complete([Message(role="user", content="q")])
    assert c.content == "Let me think… The answer is 42."


@pytest.mark.asyncio
@respx.mock
async def test_thinking_tags_stripped_from_content(ollama_settings):
    respx.post("http://test-ollama:11434/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "<think>pondering…</think>\n\nFinal answer."},
                        "finish_reason": "stop",
                    }
                ]
            },
        )
    )
    async with OllamaProvider(ollama_settings) as p:
        c = await p.complete([Message(role="user", content="q")])
    assert c.content == "Final answer."


@pytest.mark.asyncio
@respx.mock
async def test_reasoning_effort_sent_in_payload(ollama_settings):
    import json

    route = respx.post("http://test-ollama:11434/v1/chat/completions").mock(
        return_value=httpx.Response(
            200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
        )
    )
    ollama_settings.reasoning_effort = "none"
    async with OllamaProvider(ollama_settings) as p:
        await p.complete([Message(role="user", content="q")])
    body = json.loads(route.calls.last.request.content)
    assert body["reasoning_effort"] == "none"


@pytest.mark.asyncio
@respx.mock
async def test_error_surfaces(ollama_settings):
    respx.post("http://test-ollama:11434/v1/chat/completions").mock(
        return_value=httpx.Response(500, text="boom")
    )
    async with OllamaProvider(ollama_settings) as p:
        with pytest.raises(ProviderError):
            await p.complete([Message(role="user", content="hi")])
