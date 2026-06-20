import httpx
import pytest
import respx

from xrig.agent.context_vars import current_session
from xrig.agent.native_tools import register_default_tools
from xrig.agent.tools import ToolRegistry


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("XRIG_HOME", str(tmp_path))
    from xrig.config import get_settings

    s = get_settings(reload=True)
    s.ensure_dirs()
    return s


@pytest.mark.asyncio
async def test_clock_and_registration(settings):
    reg = ToolRegistry()
    register_default_tools(reg, memory=None, settings=settings)
    names = {s.name for s in reg.specs()}
    assert "get_current_time" in names
    assert "list_files" in names and "read_file" in names
    assert "web_fetch" in names and "web_search" in names  # web_enabled default
    assert "run_shell" in names  # shell ON by default now
    out = await reg.invoke("get_current_time", {})
    assert "current time" in out.lower()


@pytest.mark.asyncio
async def test_calculator(settings):
    reg = ToolRegistry()
    register_default_tools(reg, memory=None, settings=settings)
    assert any(s.name == "calculator" for s in reg.specs())

    # the exact case the model kept getting wrong
    assert await reg.invoke("calculator", {"expression": "(800 - 600) / 2"}) == "(800 - 600) / 2 = 100"
    # integer-valued floats render as ints; scientific functions work
    assert await reg.invoke("calculator", {"expression": "2 ** 10"}) == "2 ** 10 = 1024"
    assert "= 5040" in await reg.invoke("calculator", {"expression": "factorial(7)"})
    assert "1.41" in await reg.invoke("calculator", {"expression": "sqrt(2)"})

    # safety: no arbitrary code / names
    bad = await reg.invoke("calculator", {"expression": "__import__('os').system('echo hi')"})
    assert bad.startswith("error")
    assert "error" in await reg.invoke("calculator", {"expression": "1/0"})


@pytest.mark.asyncio
async def test_runtime_toggle(settings):
    reg = ToolRegistry()
    register_default_tools(reg, memory=None, settings=settings)
    assert any(s.name == "get_current_time" for s in reg.specs())

    # disabling hides it from the model and refuses invocation
    assert reg.set_enabled("get_current_time", False)
    assert not any(s.name == "get_current_time" for s in reg.specs())
    assert "disabled" in await reg.invoke("get_current_time", {})
    # still listed for the GUI, just off
    assert any(t.spec.name == "get_current_time" and not t.enabled for t in reg.list_all())

    reg.set_enabled("get_current_time", True)
    assert any(s.name == "get_current_time" for s in reg.specs())


@pytest.mark.asyncio
async def test_filesystem_sandbox(settings):
    (settings.workspace_dir / "notes.txt").write_text("hello workspace", encoding="utf-8")
    reg = ToolRegistry()
    register_default_tools(reg, memory=None, settings=settings)

    listing = await reg.invoke("list_files", {"path": "."})
    assert "notes.txt" in listing
    assert await reg.invoke("read_file", {"path": "notes.txt"}) == "hello workspace"

    # path traversal must be refused
    escaped = await reg.invoke("read_file", {"path": "../../../../etc/passwd"})
    assert "outside the workspace sandbox" in escaped


@pytest.mark.asyncio
async def test_shell_gated_and_allowlisted(tmp_path, monkeypatch):
    monkeypatch.setenv("XRIG_HOME", str(tmp_path))
    monkeypatch.setenv("XRIG_TOOLS__SHELL_ENABLED", "true")
    from xrig.config import get_settings

    s = get_settings(reload=True)
    s.ensure_dirs()
    reg = ToolRegistry()
    register_default_tools(reg, memory=None, settings=s)
    assert reg.has("run_shell")

    ok = await reg.invoke("run_shell", {"command": "echo hello-from-shell"})
    assert "hello-from-shell" in ok

    denied = await reg.invoke("run_shell", {"command": "rm -rf /"})
    assert "not allow-listed" in denied


@pytest.mark.asyncio
@respx.mock
async def test_web_fetch_uses_browser_user_agent(settings):
    route = respx.get("https://example.org/page").mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/html"},
            text="<html><body><h1>Hi</h1><p>body text</p></body></html>",
        )
    )
    reg = ToolRegistry()
    register_default_tools(reg, memory=None, settings=settings)

    out = await reg.invoke("web_fetch", {"url": "https://example.org/page"})
    assert "body text" in out  # HTML stripped to text
    # the fix: present as a real browser so sites like Wikipedia don't 403
    assert route.calls.last.request.headers["user-agent"].startswith("Mozilla/")


@pytest.mark.asyncio
async def test_memory_tools(settings):
    class FakeMem:
        def __init__(self):
            self.stored = []

        async def recall(self, session, query):
            return f"recall({session}:{query})"

        async def remember(self, session, fact):
            self.stored.append((session, fact))

    mem = FakeMem()
    reg = ToolRegistry()
    register_default_tools(reg, memory=mem, settings=settings)
    current_session.set("sess-1")

    assert await reg.invoke("recall_memory", {"query": "laptop"}) == "recall(sess-1:laptop)"
    res = await reg.invoke("remember_fact", {"fact": "Ari likes mint"})
    assert "Stored" in res
    assert mem.stored == [("sess-1", "Ari likes mint")]
