"""End-to-end integration test: real knowledge base -> real ingestion -> real chunking
-> real embeddings/FAISS -> mocked LLM -> answer + citations. Only the LLM call itself
is mocked, per the project's testing rule (no paid API calls in the test suite).
"""
from __future__ import annotations

from src.chunking.chunker import ChunkConfig, chunk_documents
from src.generation.rag_pipeline import answer_question
from src.ingestion.loader import load_knowledge_base
from src.retrieval.vector_store import build_index
from src.utils.config import RAW_DATA_DIR

CHUNK_CONFIG = ChunkConfig(strategy="recursive", chunk_size=300, chunk_overlap=45)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def test_full_pipeline_relevant_question(mock_llm_factory):
    docs = load_knowledge_base(RAW_DATA_DIR)
    chunks = chunk_documents(docs, CHUNK_CONFIG)
    store = build_index(chunks, EMBEDDING_MODEL)
    llm = mock_llm_factory("You can request a refund within 7 days of the charge date, if usage is under 20% [1][2][3][4][5].")

    result = answer_question(
        "How many days do I have to request a refund?", store, llm, top_k=5, score_threshold=0.35
    )

    assert result.guardrail_triggered is None
    assert len(llm.calls) == 1
    citation_sources = {c.source for c in result.citations}
    assert "refund_policy_v2.md" in citation_sources


def test_full_pipeline_out_of_domain_question_never_calls_llm(mock_llm_factory):
    docs = load_knowledge_base(RAW_DATA_DIR)
    chunks = chunk_documents(docs, CHUNK_CONFIG)
    store = build_index(chunks, EMBEDDING_MODEL)
    llm = mock_llm_factory("this must never be returned")

    result = answer_question("Who is the CEO of Tesla?", store, llm, top_k=5, score_threshold=0.35)

    assert result.guardrail_triggered == "low_relevance"
    assert len(llm.calls) == 0


def test_full_pipeline_covers_all_18_source_documents():
    """Sanity check that the whole knowledge base is actually wired into ingestion, not a
    subset -- guards against a future doc being silently excluded."""
    docs = load_knowledge_base(RAW_DATA_DIR)
    sources = {d.metadata["source"] for d in docs}
    assert len(sources) == 18
