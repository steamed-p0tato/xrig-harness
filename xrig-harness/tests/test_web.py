"""Web smoke tests — routes render, memory off so no embedded DB spins up.

The chat WebSocket against a live model is verified manually (needs llama-server).
"""

import pytest
from starlette.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("XRIG_HOME", str(tmp_path))
    monkeypatch.setenv("XRIG_MEMORY__ENABLED", "false")
    # point llama at a dead port so llama_ready() is deterministically False
    monkeypatch.setenv("XRIG_LLAMA__BASE_URL", "http://127.0.0.1:19099/v1")
    from xrig.config import get_settings

    get_settings(reload=True)
    from xrig.web.app import create_app

    app = create_app()
    with TestClient(app) as c:
        yield c


def test_chat_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Chat" in r.text
    assert "/ws/chat" in r.text


def test_models_page_and_status(client):
    r = client.get("/models")
    assert r.status_code == 200
    assert "Load model" in r.text

    s = client.get("/models/status")
    assert s.status_code == 200
    assert "stopped" in s.text  # nothing loaded


def test_models_page_has_provider_selector(client):
    r = client.get("/models")
    assert r.status_code == 200
    assert "Provider" in r.text
    # default provider is llama.cpp → offers a switch to Ollama
    assert "Switch to Ollama" in r.text


def test_provider_switch_to_ollama_and_back(client):
    # switching follows the 303 redirect back to the re-rendered /models page
    r = client.post("/models/provider", data={"provider": "ollama"})
    assert r.status_code == 200
    assert "Ollama model" in r.text
    assert "Switch to llama.cpp" in r.text

    r2 = client.post("/models/provider", data={"provider": "llama_cpp"})
    assert r2.status_code == 200
    assert "Load model" in r2.text


def test_memory_search_disabled(client):
    r = client.get("/memory/search", params={"q": "hi"})
    assert r.status_code == 200
    assert r.json() == {"enabled": False, "result": ""}


def test_channels_page(client):
    r = client.get("/channels")
    assert r.status_code == 200
    assert "Channels" in r.text

    # WhatsApp not enabled by default → QR endpoint reports that.
    q = client.get("/channels/whatsapp/qr")
    assert q.status_code == 200
    assert "not enabled" in q.text


def test_tools_page_and_toggle(client):
    r = client.get("/tools")
    assert r.status_code == 200
    assert "get_current_time" in r.text and "run_shell" in r.text

    # toggling returns the updated row fragment with the switch flipped
    t = client.post("/tools/toggle", data={"name": "get_current_time", "enabled": "off"})
    assert t.status_code == 200
    assert 'id="tool-get_current_time"' in t.text
    assert 'class="switch "' in t.text or 'class="switch"' in t.text  # now off


def test_tools_command(client):
    with client.websocket_connect("/ws/chat") as ws:
        ws.send_json({"message": "/tools", "session": "web"})
        msg = ws.receive_json()
        assert msg["type"] == "tools"
        assert not msg.get("detailed")
        names = {t["name"] for t in msg["tools"]}
        assert "get_current_time" in names and "run_shell" in names


def test_tools_help_command(client):
    with client.websocket_connect("/ws/chat") as ws:
        ws.send_json({"message": "/tools_help", "session": "web"})
        msg = ws.receive_json()
        assert msg["type"] == "tools" and msg["detailed"] is True
        t = {x["name"]: x for x in msg["tools"]}
        # detailed entries carry a description and a usage hint
        assert t["web_search"]["desc"] and t["web_search"]["usage"]


def test_chat_ws_without_model(client):
    with client.websocket_connect("/ws/chat") as ws:
        ws.send_json({"message": "hello", "session": "web"})
        msg = ws.receive_json()
        assert msg["type"] == "error"
        assert "llama-server" in msg["message"]
