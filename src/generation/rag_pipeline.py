"""End-to-end RAG orchestration: retrieve -> guardrail check -> generate -> guardrail check
-> citations. This is the single function the Streamlit app, API-style scripts, and tests
all call, so guardrail behavior is defined in exactly one place.

Guardrail cases implemented here:
  - Case 2 (no relevant context): if the top retrieval score is below the configured
    threshold, we short-circuit to the "insufficient information" message WITHOUT calling
    the LLM at all -- cheaper, faster, and removes any chance of the LLM answering from
    general knowledge when nothing relevant was retrieved.
  - Case 3 (out-of-domain): same mechanism as Case 2 in practice, since an out-of-domain
    question has no genuinely relevant chunk to score highly; the LLM is also instructed
    (system prompt) to self-decline via the INSUFFICIENT_CONTEXT sentinel as a second layer
    of defense if a borderline question slips past the score threshold.
  - Case 4 (ambiguous) and Case 5 (conflicting information) are handled by prompt
    instructions (the LLM asks a clarifying question, or prefers the current-status
    document and notes what changed) rather than hard-coded branches here, since detecting
    ambiguity/conflict is inherently a language-understanding task -- validated in the
    generation evaluation (Phase 12), not asserted here.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from langchain_community.vectorstores import FAISS
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from src.generation.citations import Citation, resolve_citations
from src.generation.llm_utils import invoke_with_retry
from src.generation.prompts import (
    INSUFFICIENT_CONTEXT_SENTINEL,
    INSUFFICIENT_INFO_MESSAGE,
    SYSTEM_PROMPT,
    build_user_message,
)
from src.retrieval.retriever import RetrievedChunk, similarity_topk
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class RAGResponse:
    answer: str
    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]
    guardrail_triggered: str | None  # None | "empty_question" | "low_relevance" | "llm_declined"
    used_chunks: list[RetrievedChunk] = field(default_factory=list)  # chunks the answer cites


def answer_question(
    question: str,
    store: FAISS,
    llm: BaseChatModel,
    top_k: int,
    score_threshold: float,
) -> RAGResponse:
    if not question or not question.strip():
        return RAGResponse(
            answer="Please enter a question.",
            citations=[],
            retrieved_chunks=[],
            guardrail_triggered="empty_question",
        )

    retrieved = similarity_topk(store, question, k=top_k)
    top_score = retrieved[0].score if retrieved else -1.0

    if not retrieved or top_score < score_threshold:
        logger.info(
            "Guardrail low_relevance (top_score=%.3f < threshold=%.3f): %r",
            top_score, score_threshold, question,
        )
        return RAGResponse(
            answer=INSUFFICIENT_INFO_MESSAGE,
            citations=[],
            retrieved_chunks=retrieved,
            guardrail_triggered="low_relevance",
        )

    user_message = build_user_message(question, retrieved)
    raw_answer = invoke_with_retry(
        llm, [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_message)]
    )

    if raw_answer.startswith(INSUFFICIENT_CONTEXT_SENTINEL):
        logger.info("Guardrail llm_declined: %r", question)
        return RAGResponse(
            answer=INSUFFICIENT_INFO_MESSAGE,
            citations=[],
            retrieved_chunks=retrieved,
            guardrail_triggered="llm_declined",
        )

    answer, citations, used_chunks = resolve_citations(raw_answer, retrieved)
    if not citations:
        logger.warning("Answer cites no passage: %r", question)
    return RAGResponse(
        answer=answer,
        citations=citations,
        retrieved_chunks=retrieved,
        guardrail_triggered=None,
        used_chunks=used_chunks,
    )
