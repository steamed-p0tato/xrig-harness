import pytest

from xrig.conversations import ConversationStore


@pytest.mark.asyncio
async def test_create_append_title_and_messages(tmp_path):
    store = ConversationStore(tmp_path / "conv")
    cid = await store.create()
    assert store.exists(cid)
    assert store.get(cid)["title"] == "New chat"

    await store.append(cid, "user", "Hello there, how are you doing today friend?")
    await store.append(cid, "assistant", "I'm well!")
    # auto-titled from first user message
    assert store.get(cid)["title"].startswith("Hello there")
    msgs = store.messages(cid)
    assert [m.role for m in msgs] == ["user", "assistant"]
    assert msgs[1].content == "I'm well!"


@pytest.mark.asyncio
async def test_pin_sorts_to_top(tmp_path):
    store = ConversationStore(tmp_path / "conv")
    a = await store.create("first")
    b = await store.create("second")
    # b is newest → on top initially
    assert store.list()[0]["id"] == b
    await store.set_pinned(a, True)
    assert store.list()[0]["id"] == a  # pinned wins


@pytest.mark.asyncio
async def test_delete_removes_transcript(tmp_path):
    store = ConversationStore(tmp_path / "conv")
    cid = await store.create()
    await store.append(cid, "user", "hi")
    assert (store.transcripts / f"{cid}.json").is_file()
    await store.delete(cid)
    assert not store.exists(cid)
    assert not (store.transcripts / f"{cid}.json").is_file()
