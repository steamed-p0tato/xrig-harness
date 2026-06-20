import httpx
import pytest
import respx

from xrig.agent.loop import AgentLoop
from xrig.agent.tools import ToolRegistry
from xrig.config import AgentSettings
from xrig.providers.llama_cpp import LlamaCppProvider
from xrig.types import ToolSpec

URL = "http://test-llama:18791/v1/chat/completions"


@pytest.mark.asyncio
@respx.mock
async def test_turn_with_tool_then_final(llama_settings):
    # First call → tool request; second call → final text.
    route = respx.post(URL)
    route.side_effect = [
        httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {"name": "echo", "arguments": '{"x": "hi"}'},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
        ),
        httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "done: hi"}, "finish_reason": "stop"}
                ]
            },
        ),
    ]

    tools = ToolRegistry()
    called = {}

    async def echo(args):
        called.update(args)
        return f"echoed {args.get('x')}"

    tools.register(
        ToolSpec(name="echo", description="echo", parameters={"type": "object"}), echo
    )

    async with LlamaCppProvider(llama_settings) as p:
        loop = AgentLoop(provider=p, settings=AgentSettings(), tools=tools)
        result = await loop.run_turn("say hi")

    assert result.text == "done: hi"
    assert result.tool_iterations == 1
    assert called == {"x": "hi"}


@pytest.mark.asyncio
@respx.mock
async def test_run_turn_sends_image_content(llama_settings):
    import json

    route = respx.post(URL).mock(
        return_value=httpx.Response(
            200, json={"choices": [{"message": {"content": "a red square"}, "finish_reason": "stop"}]}
        )
    )
    async with LlamaCppProvider(llama_settings) as p:
        loop = AgentLoop(provider=p, settings=AgentSettings(), tools=ToolRegistry())
        result = await loop.run_turn(
            "what is this?", images=["data:image/png;base64,AAAA"]
        )

    body = json.loads(route.calls.last.request.content)
    user = [m for m in body["messages"] if m["role"] == "user"][-1]
    assert isinstance(user["content"], list)
    kinds = [part["type"] for part in user["content"]]
    assert "text" in kinds and "image_url" in kinds
    assert result.text == "a red square"


@pytest.mark.asyncio
@respx.mock
async def test_run_turn_sends_audio_content(llama_settings):
    import json

    route = respx.post(URL).mock(
        return_value=httpx.Response(
            200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
        )
    )
    async with LlamaCppProvider(llama_settings) as p:
        loop = AgentLoop(provider=p, settings=AgentSettings(), tools=ToolRegistry())
        await loop.run_turn("transcribe this", audio=["BASE64WAVDATA"])

    body = json.loads(route.calls.last.request.content)
    user = [m for m in body["messages"] if m["role"] == "user"][-1]
    kinds = [part["type"] for part in user["content"]]
    assert "input_audio" in kinds


@pytest.mark.asyncio
@respx.mock
async def test_run_turn_survives_memory_ingest_failure(llama_settings):
    # The reply is computed before ingest; a failing memory backend (e.g. on
    # Ollama, when graphiti's llama-server extraction target is down) must not
    # sink the turn — otherwise WhatsApp/CLI send nothing.
    respx.post(URL).mock(
        return_value=httpx.Response(
            200, json={"choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}]}
        )
    )

    class BadMemory:
        async def recall(self, *a):
            return ""

        async def recent(self, *a):
            return []

        async def ingest(self, *a):
            raise RuntimeError("llama-server down")

    async with LlamaCppProvider(llama_settings) as p:
        loop = AgentLoop(
            provider=p, settings=AgentSettings(), tools=ToolRegistry(), memory=BadMemory()
        )
        result = await loop.run_turn("hi")

    assert result.text == "hello"


@pytest.mark.asyncio
@respx.mock
async def test_converse_emits_tool_then_token(llama_settings):
    route = respx.post(URL)
    route.side_effect = [
        httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {"name": "clock", "arguments": "{}"},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
        ),
        httpx.Response(
            200,
            json={"choices": [{"message": {"content": "it is noon"}, "finish_reason": "stop"}]},
        ),
    ]
    tools = ToolRegistry()

    async def clock(args):
        return "12:00"

    tools.register(ToolSpec(name="clock", description="x", parameters={"type": "object"}), clock)

    async with LlamaCppProvider(llama_settings) as p:
        loop = AgentLoop(provider=p, settings=AgentSettings(), tools=tools)
        events = [ev async for ev in loop.converse("time?")]

    assert {"type": "tool", "name": "clock", "args": {}} in events
    assert {"type": "token", "text": "it is noon"} in events
