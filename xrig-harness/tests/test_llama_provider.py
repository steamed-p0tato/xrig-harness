import httpx
import pytest
import respx

from xrig.providers.llama_cpp import LlamaCppProvider, LlamaError
from xrig.types import Message, ToolSpec


@pytest.mark.asyncio
@respx.mock
async def test_complete_plain(llama_settings):
    respx.post("http://test-llama:18791/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "hello there"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            },
        )
    )
    async with LlamaCppProvider(llama_settings) as p:
        c = await p.complete([Message(role="user", content="hi")])
    assert c.content == "hello there"
    assert c.prompt_tokens == 5
    assert not c.tool_calls


@pytest.mark.asyncio
@respx.mock
async def test_complete_tool_call(llama_settings):
    respx.post("http://test-llama:18791/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "get_time",
                                        "arguments": '{"tz": "UTC"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            },
        )
    )
    spec = ToolSpec(name="get_time", description="x", parameters={"type": "object"})
    async with LlamaCppProvider(llama_settings) as p:
        c = await p.complete([Message(role="user", content="time?")], tools=[spec])
    assert len(c.tool_calls) == 1
    assert c.tool_calls[0].name == "get_time"
    assert c.tool_calls[0].arguments == {"tz": "UTC"}


@pytest.mark.asyncio
@respx.mock
async def test_health_and_error(llama_settings):
    respx.get("http://test-llama:18791/health").mock(return_value=httpx.Response(200))
    respx.post("http://test-llama:18791/v1/chat/completions").mock(
        return_value=httpx.Response(500, text="boom")
    )
    async with LlamaCppProvider(llama_settings) as p:
        assert await p.health() is True
        with pytest.raises(LlamaError):
            await p.complete([Message(role="user", content="hi")])
