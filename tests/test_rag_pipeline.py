from __future__ import annotations

from src.generation.prompts import INSUFFICIENT_CONTEXT_SENTINEL, INSUFFICIENT_INFO_MESSAGE
from src.generation.rag_pipeline import answer_question


def test_relevant_question_calls_llm_and_returns_citations(tiny_store, mock_llm_factory):
    llm = mock_llm_factory("You can request a refund within 7 days of the charge date [1].")

    result = answer_question(
        "How many days do I have to request a refund?", tiny_store, llm, top_k=3, score_threshold=0.2
    )

    assert result.guardrail_triggered is None
    assert "7 days" in result.answer
    assert len(result.retrieved_chunks) == 3
    assert len(result.citations) == 1  # only the passage the answer marks
    assert result.used_chunks == result.retrieved_chunks[:1]
    assert len(llm.calls) == 1  # LLM was actually invoked


def test_low_relevance_question_short_circuits_without_calling_llm(tiny_store, mock_llm_factory):
    llm = mock_llm_factory("this should never be returned")

    result = answer_question(
        "Who is the CEO of Tesla?", tiny_store, llm, top_k=3, score_threshold=0.9  # unreachable threshold
    )

    assert result.guardrail_triggered == "low_relevance"
    assert result.answer == INSUFFICIENT_INFO_MESSAGE
    assert result.citations == []
    assert len(llm.calls) == 0  # LLM must NOT have been called


def test_llm_declining_via_sentinel_suppresses_citations(tiny_store, mock_llm_factory):
    llm = mock_llm_factory(INSUFFICIENT_CONTEXT_SENTINEL)

    result = answer_question(
        "How many days do I have to request a refund?", tiny_store, llm, top_k=3, score_threshold=0.2
    )

    assert result.guardrail_triggered == "llm_declined"
    assert result.answer == INSUFFICIENT_INFO_MESSAGE
    assert result.citations == []


def test_empty_question_never_touches_retrieval_or_llm(tiny_store, mock_llm_factory):
    llm = mock_llm_factory("should not be called")

    result = answer_question("   ", tiny_store, llm, top_k=3, score_threshold=0.2)

    assert result.guardrail_triggered == "empty_question"
    assert result.retrieved_chunks == []
    assert len(llm.calls) == 0


def test_answer_without_markers_shows_no_sources(tiny_store, mock_llm_factory):
    llm = mock_llm_factory("The current refund window is 7 days.")

    result = answer_question("refund window", tiny_store, llm, top_k=3, score_threshold=0.2)

    assert result.answer == "The current refund window is 7 days."
    assert result.citations == []


def test_prompt_numbers_match_the_resolved_chunks(tiny_store, mock_llm_factory):
    """The number the LLM sees for a passage must resolve to that same passage."""
    llm = mock_llm_factory("x [2]")

    result = answer_question("refund window", tiny_store, llm, top_k=3, score_threshold=0.2)

    cited = result.used_chunks[0].document
    assert f"[2] {cited.metadata['title']} — {cited.metadata['section']}" in llm.calls[0][1].content
