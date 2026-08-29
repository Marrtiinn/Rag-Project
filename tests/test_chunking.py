from __future__ import annotations

from langchain_core.documents import Document

from src.chunking.chunker import ChunkConfig, chunk_documents


def _make_doc(source: str, text: str) -> Document:
    return Document(page_content=text, metadata={"source": source, "category": "test"})


def test_recursive_chunking_splits_long_text():
    long_text = "Sentence one. " * 100  # ~1400 chars
    doc = _make_doc("long.md", long_text)

    chunks = chunk_documents([doc], ChunkConfig("recursive", chunk_size=300, chunk_overlap=45))

    assert len(chunks) > 1
    assert all(len(c.page_content) <= 300 + 50 for c in chunks)  # splitter isn't always exact at boundaries


def test_short_text_produces_single_chunk():
    doc = _make_doc("short.md", "This is a short section that fits in one chunk.")

    chunks = chunk_documents([doc], ChunkConfig("recursive", chunk_size=300, chunk_overlap=45))

    assert len(chunks) == 1
    assert chunks[0].page_content == doc.page_content


def test_chunk_metadata_preserved_and_chunk_id_assigned():
    doc = _make_doc("refund_policy_v2.md", "Some content here. " * 30)

    chunks = chunk_documents([doc], ChunkConfig("recursive", chunk_size=300, chunk_overlap=45))

    for i, chunk in enumerate(chunks, start=1):
        assert chunk.metadata["source"] == "refund_policy_v2.md"
        assert chunk.metadata["category"] == "test"
        assert chunk.metadata["chunk_id"] == f"refund_policy_v2_{i:03d}"
        assert chunk.metadata["chunking_strategy"] == "recursive"


def test_chunk_ids_are_independent_per_source_file():
    doc_a = _make_doc("a.md", "Content A. " * 30)
    doc_b = _make_doc("b.md", "Content B. " * 30)

    chunks = chunk_documents([doc_a, doc_b], ChunkConfig("fixed", chunk_size=100, chunk_overlap=10))

    a_ids = [c.metadata["chunk_id"] for c in chunks if c.metadata["source"] == "a.md"]
    b_ids = [c.metadata["chunk_id"] for c in chunks if c.metadata["source"] == "b.md"]
    assert a_ids[0] == "a_001"
    assert b_ids[0] == "b_001"


def test_unknown_strategy_raises():
    import pytest

    with pytest.raises(ValueError):
        chunk_documents([_make_doc("x.md", "text")], ChunkConfig("bogus", 300, 45))
