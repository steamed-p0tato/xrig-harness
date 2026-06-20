import pytest

from xrig.memory.recent_buffer import RecentBuffer
from xrig.types import Message


def test_recent_buffer_roundtrip_and_trim(tmp_path):
    buf = RecentBuffer(tmp_path / "recent", max_turns=2)  # 4 messages max
    buf.append(
        "s1",
        [
            Message(role="user", content="hi"),
            Message(role="assistant", content="hello"),
            # tool/system noise must be dropped from the live buffer
            Message(role="tool", content="noise", tool_call_id="x"),
        ],
    )
    loaded = buf.load("s1")
    assert [m.role for m in loaded] == ["user", "assistant"]

    # exceed the cap → oldest trimmed
    buf.append(
        "s1",
        [
            Message(role="user", content="q2"),
            Message(role="assistant", content="a2"),
            Message(role="user", content="q3"),
            Message(role="assistant", content="a3"),
        ],
    )
    loaded = buf.load("s1")
    assert len(loaded) == 4
    assert loaded[-1].content == "a3"
    assert loaded[0].content not in ("hi",)  # earliest got evicted


@pytest.mark.asyncio
async def test_embedded_db_persists_across_reopen(tmp_path):
    """Regression: the embedded FalkorDB must flush to disk on close so memory
    survives restarts (the redislite never-awaited-shutdown bug)."""
    redislite = pytest.importorskip("redislite")
    db_path = str(tmp_path / "graph.rdb")

    db = redislite.AsyncFalkorDB(dbfilename=db_path)
    g = db.select_graph("t")
    await g.query("CREATE (:Person {name:'Ari', laptop:'ThinkPad X1'})")
    await db.connection.execute_command("SAVE")  # what GraphitiMemory.close() does
    await db.aclose()

    db2 = redislite.AsyncFalkorDB(dbfilename=db_path)
    res = await db2.select_graph("t").query("MATCH (p:Person) RETURN p.name, p.laptop")
    await db2.aclose()
    assert res.result_set == [["Ari", "ThinkPad X1"]]


@pytest.mark.asyncio
async def test_graphiti_embedded_start_and_empty_recall(tmp_path, monkeypatch):
    """Full storage stack: embedded FalkorDB + fastembed + index build, no LLM.

    Downloads the BGE embedder model on first run; skips if offline.
    """
    pytest.importorskip("graphiti_core")
    pytest.importorskip("redislite")
    monkeypatch.setenv("XRIG_HOME", str(tmp_path))

    from xrig.config import get_settings
    from xrig.memory.graphiti_memory import GraphitiMemory

    settings = get_settings(reload=True)
    mem = GraphitiMemory(settings)
    try:
        await mem.start()
    except Exception as exc:  # model download / native lib issues → skip, don't fail CI
        pytest.skip(f"embedded stack unavailable in this env: {exc}")

    try:
        # Empty graph → recall returns empty string, recent returns [].
        assert await mem.recall("s1", "anything") == ""
        assert await mem.recent("s1") == []
    finally:
        await mem.close()
