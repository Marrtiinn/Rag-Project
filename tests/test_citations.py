from __future__ import annotations

import pytest
from langchain_core.documents import Document

from src.generation.citations import format_citations, resolve_citations, strip_markers
from src.retrieval.retriever import RetrievedChunk


def _chunk(source, section, status="current", score=0.5):
    doc = Document(page_content="x", metadata={"title": source, "source": source, "section": section, "status": status})
    return RetrievedChunk(document=doc, score=score)


CHUNKS = [
    _chunk("refund_v2.md", "Window"),
    _chunk("refund_v2.md", "Window"),  # second chunk of the same section
    _chunk("refund_v1.md", "Window", "deprecated"),
    _chunk("faq.md", "Refund"),
]


def _cited(answer):
    text, citations, used = resolve_citations(answer, CHUNKS)
    return text, [c.source for c in citations], [CHUNKS.index(u) + 1 for u in used]


def test_only_marked_passages_are_cited():
    assert _cited("Within 7 days [1].") == ("Within 7 days [1].", ["refund_v2.md"], [1])


def test_answer_without_markers_has_no_citations():
    assert _cited("Which plan are you on?") == ("Which plan are you on?", [], [])


def test_markers_are_renumbered_in_order_of_use():
    text, sources, _ = _cited("From the FAQ [4]. It was 14 days [3].")
    assert text == "From the FAQ [1]. It was 14 days [2]."
    assert sources == ["faq.md", "refund_v1.md"]


def test_chunks_of_one_section_share_a_citation():
    chunks = CHUNKS
    text, citations, used = resolve_citations("7 days [1][2], 20% usage [2, 4].", chunks)
    assert text == "7 days [1] [1], 20% usage [1][2]."
    assert len(citations) == 2 and len(used) == 3


@pytest.mark.parametrize("marker", ["[0]", "[5]", "[99]"])
def test_unknown_passage_numbers_are_removed(marker):
    assert _cited(f"Within 7 days {marker}.") == ("Within 7 days.", [], [])


def test_line_breaks_are_kept():
    assert _cited("- Basic [1]\n- Pro [4]")[0] == "- Basic [1]\n- Pro [2]"


def test_strip_markers():
    assert strip_markers("7 days [1][2]. More [3, 4].") == "7 days. More."


def test_format_citations_marks_deprecated_sources():
    _, citations, _ = resolve_citations("a [1] b [3]", CHUNKS)
    lines = format_citations(citations).splitlines()
    assert lines[0].startswith("[1]") and "(deprecated)" not in lines[0]
    assert lines[1].startswith("[2]") and "(deprecated)" in lines[1]
