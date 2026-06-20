import pytest

from xrig.knowledge.extract import chunk_text, extract_text
from xrig.knowledge.store import KnowledgeStore, group_id


def test_extract_and_chunk(tmp_path):
    f = tmp_path / "code.py"
    f.write_text("def hello():\n    return 'hi'\n\n" + ("x = 1\n" * 400), encoding="utf-8")
    text = extract_text(f)
    assert "def hello" in text
    chunks = chunk_text(text, target=300)
    assert len(chunks) > 1
    assert all(c.strip() for c in chunks)


def test_extract_rejects_binary(tmp_path):
    from xrig.knowledge.extract import ExtractError

    f = tmp_path / "blob.bin"
    f.write_bytes(b"\x00\x01\x02binary\x00stuff")
    with pytest.raises(ExtractError):
        extract_text(f)


class FakeMem:
    def __init__(self):
        self.docs = []
        self.ready = True

    async def add_document(self, gid, name, body):
        self.docs.append((gid, body))

    async def recall_in(self, gid, query):
        return f"hits in {gid} for {query}"


@pytest.mark.asyncio
async def test_build_and_recall(tmp_path):
    mem = FakeMem()
    store = KnowledgeStore(tmp_path / "knowledge", memory=mem)

    src = tmp_path / "doc.md"
    src.write_text("# Title\n\nPara one.\n\nPara two about pizza.\n\nPara three.", encoding="utf-8")

    slug = await store.create("My Doc", "doc.md")
    assert store.get(slug)["status"] == "pending"

    await store.build(slug, [src])
    kg = store.get(slug)
    assert kg["status"] == "ready"
    assert kg["done"] == kg["total"] > 0
    # episodes landed in the kg_<slug> group
    assert all(gid == group_id(slug) for gid, _ in mem.docs)

    out = await store.recall(slug, "pizza")
    assert group_id(slug) in out


@pytest.mark.asyncio
async def test_build_folder_skips_binaries(tmp_path):
    mem = FakeMem()
    store = KnowledgeStore(tmp_path / "k", memory=mem)
    d = tmp_path / "proj"
    d.mkdir()
    (d / "a.md").write_text("# A\n\nAlpha content here.", encoding="utf-8")
    (d / "b.py").write_text("def f():\n    return 42\n", encoding="utf-8")
    (d / "img.bin").write_bytes(b"\x00\x01binary\x00")  # should be skipped

    slug = await store.create("proj", "proj/ (3 files)")
    await store.build(slug, [d / "a.md", d / "b.py", d / "img.bin"])
    kg = store.get(slug)
    assert kg["status"] == "ready"
    assert kg["files"] == 3
    assert kg["skipped"] == 1  # the binary
    assert kg["total"] >= 2  # at least one chunk from each text file
    assert all(gid == group_id(slug) for gid, _ in mem.docs)


@pytest.mark.asyncio
async def test_build_errors_on_empty(tmp_path):
    store = KnowledgeStore(tmp_path / "k", memory=FakeMem())
    src = tmp_path / "empty.txt"
    src.write_text("   \n\n   ", encoding="utf-8")
    slug = await store.create("empty", "empty.txt")
    await store.build(slug, [src])
    assert store.get(slug)["status"] == "error"
