from __future__ import annotations

from langchain_core.documents import Document

from src.generation.citations import build_citations, format_citations
from src.retrieval.retriever import RetrievedChunk


def _chunk(source, section, status, score):
    doc = Document(
        page_content="x",
        metadata={"title": source.replace(".md", "").replace("_", " ").title(), "source": source, "section": section, "status": status},
    )
    return RetrievedChunk(document=doc, score=score)


def test_build_citations_deduplicates_by_source_and_section():
    chunks = [
        _chunk("refund_policy_v2.md", "Refund Eligibility Window", "current", 0.9),
        _chunk("refund_policy_v2.md", "Refund Eligibility Window", "current", 0.7),  # duplicate section
        _chunk("refund_policy_v2.md", "Refund Method and Timing", "current", 0.6),
    ]

    citations = build_citations(chunks)

    assert len(citations) == 2
    assert citations[0].section == "Refund Eligibility Window"
    assert citations[1].section == "Refund Method and Timing"


def test_build_citations_never_invents_a_source_not_retrieved():
    chunks = [_chunk("faq.md", "How do I reset my password?", "current", 0.8)]

    citations = build_citations(chunks)

    assert len(citations) == 1
    assert citations[0].source == "faq.md"


def test_format_citations_marks_deprecated_sources():
    chunks = [
        _chunk("refund_policy_v2.md", "Refund Eligibility Window", "current", 0.9),
        _chunk("refund_policy_v1.md", "Refund Eligibility Window (old)", "deprecated", 0.5),
    ]
    citations = build_citations(chunks)

    formatted = format_citations(citations)

    assert "[1]" in formatted and "[2]" in formatted
    assert "(deprecated)" in formatted
    lines = formatted.splitlines()
    assert "(deprecated)" not in lines[0]
    assert "(deprecated)" in lines[1]
