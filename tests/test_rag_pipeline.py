from __future__ import annotations

from src.generation.prompts import INSUFFICIENT_CONTEXT_SENTINEL, INSUFFICIENT_INFO_MESSAGE
from src.generation.rag_pipeline import answer_question


def test_relevant_question_calls_llm_and_returns_citations(tiny_store, mock_llm_factory):
    llm = mock_llm_factory("You can request a refund within 7 days of the charge date.")

    result = answer_question(
        "How many days do I have to request a refund?", tiny_store, llm, top_k=3, score_threshold=0.2
    )

    assert result.guardrail_triggered is None
    assert "7 days" in result.answer
    assert len(result.citations) > 0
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


def test_citations_never_include_a_deprecated_source_the_llm_didnt_see(tiny_store, mock_llm_factory):
    """Regression guard: citations must be built only from what was actually retrieved and
    passed to the LLM, never from anything else."""
    llm = mock_llm_factory("The current refund window is 7 days.")

    result = answer_question(
        "refund window", tiny_store, llm, top_k=3, score_threshold=0.2
    )

    retrieved_sources = {c.document.metadata["source"] for c in result.retrieved_chunks}
    citation_sources = {c.source for c in result.citations}
    assert citation_sources.issubset(retrieved_sources)
