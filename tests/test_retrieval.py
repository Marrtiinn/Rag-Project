from __future__ import annotations

from langchain_core.documents import Document

from src.retrieval.retriever import RetrievedChunk, apply_version_preference, similarity_topk


def test_similarity_topk_returns_most_relevant_first(tiny_store):
    results = similarity_topk(tiny_store, "How many days do I have to get a refund?", k=3)

    assert len(results) == 3
    sources = [r.document.metadata["source"] for r in results]
    assert sources[0] in ("refund_policy_v2.md", "refund_policy_v1.md")
    # the unrelated Basic Plan doc should score lower than both refund docs
    scores_by_source = {r.document.metadata["source"]: r.score for r in results}
    assert scores_by_source["refund_policy_v2.md"] > scores_by_source["plan_basic.md"]


def test_similarity_topk_respects_k(tiny_store):
    results = similarity_topk(tiny_store, "refund", k=1)
    assert len(results) == 1


def _chunk(source: str, category: str, status: str) -> RetrievedChunk:
    doc = Document(page_content="x", metadata={"source": source, "category": category, "status": status})
    return RetrievedChunk(document=doc, score=0.5)


def test_apply_version_preference_drops_deprecated_when_current_present():
    chunks = [
        _chunk("refund_policy_v1.md", "refund", "deprecated"),
        _chunk("refund_policy_v2.md", "refund", "current"),
        _chunk("plan_basic.md", "plans", "current"),
    ]

    filtered = apply_version_preference(chunks)

    sources = [c.document.metadata["source"] for c in filtered]
    assert "refund_policy_v1.md" not in sources
    assert "refund_policy_v2.md" in sources
    assert "plan_basic.md" in sources


def test_apply_version_preference_keeps_deprecated_when_no_current_present():
    """If only the deprecated version was retrieved (no current version in the result set),
    it should NOT be dropped -- there's nothing to prefer it over."""
    chunks = [_chunk("refund_policy_v1.md", "refund", "deprecated")]

    filtered = apply_version_preference(chunks)

    assert len(filtered) == 1
