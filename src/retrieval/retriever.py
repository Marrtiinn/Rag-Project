"""Retrieval strategies, compared empirically in Phase 7 (baseline vs improved).

- similarity_topk: baseline plain Top-K similarity search.
- similarity_with_threshold: adds a minimum-relevance floor so weak matches don't get
  passed to the LLM as if they were good context (feeds the "no sufficient information"
  guardrail).
- mmr_topk: Maximal Marginal Relevance for result diversity (avoids returning K near-duplicate
  chunks from the same section when a broader document set is more useful).
- apply_version_preference: metadata-aware re-ranking step that drops a deprecated
  document's chunk when the current version of the same policy category is already present,
  implementing the "prefer newer/current document" rule from the conflicting-documents
  requirement.
"""
from __future__ import annotations

from dataclasses import dataclass

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


@dataclass
class RetrievedChunk:
    document: Document
    score: float


def _cosine_similarity_search(store: FAISS, query: str, k: int) -> list[tuple[Document, float]]:
    """similarity_search_with_score on a COSINE-distance_strategy FAISS index returns the
    raw squared L2 distance between normalized vectors (range 0-4), NOT a 0-1 relevance
    score — LangChain's own `similarity_search_with_relevance_scores` applies a conversion
    formula (`1 - distance`) that assumes the distance is already `1 - cosine_similarity`,
    which is wrong for this index type and produces scores outside [0, 1] (confirmed by a
    direct test: a clearly relevant match scored -0.25 under the built-in method). The
    correct recovery of cosine similarity from squared L2 distance on unit vectors is
    `1 - distance / 2`, derived from ||a-b||^2 = 2 - 2*cos_sim(a,b) for unit vectors.
    """
    results = store.similarity_search_with_score(query, k=k)
    return [(doc, 1.0 - raw_distance / 2.0) for doc, raw_distance in results]


def similarity_topk(store: FAISS, query: str, k: int) -> list[RetrievedChunk]:
    results = _cosine_similarity_search(store, query, k=k)
    return [RetrievedChunk(document=doc, score=score) for doc, score in results]


def similarity_with_threshold(
    store: FAISS, query: str, k: int, score_threshold: float, fetch_k: int = 20
) -> list[RetrievedChunk]:
    candidates = _cosine_similarity_search(store, query, k=fetch_k)
    filtered = [c for c in candidates if c[1] >= score_threshold]
    return [RetrievedChunk(document=doc, score=score) for doc, score in filtered[:k]]


def mmr_topk(
    store: FAISS, query: str, k: int, fetch_k: int = 20, lambda_mult: float = 0.5
) -> list[RetrievedChunk]:
    candidates = {doc.page_content: score for doc, score in _cosine_similarity_search(store, query, k=fetch_k)}
    mmr_docs = store.max_marginal_relevance_search(query, k=k, fetch_k=fetch_k, lambda_mult=lambda_mult)
    return [RetrievedChunk(document=doc, score=candidates.get(doc.page_content, 0.0)) for doc in mmr_docs]


def apply_version_preference(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Drop a deprecated-status chunk when a current-status chunk of the same category
    is also present in the retrieved set, so conflicting policy versions don't both get
    handed to the LLM as equally-valid context."""
    current_categories = {
        c.document.metadata.get("category")
        for c in chunks
        if c.document.metadata.get("status") == "current"
    }
    return [
        c
        for c in chunks
        if not (
            c.document.metadata.get("status") == "deprecated"
            and c.document.metadata.get("category") in current_categories
        )
    ]


def retrieve_improved(
    store: FAISS,
    query: str,
    k: int,
    score_threshold: float,
    fetch_k: int = 20,
) -> list[RetrievedChunk]:
    """The 'improved' pipeline: MMR for diversity, a relevance floor, and version
    preference — combination chosen from the Phase 7 experiment results."""
    chunks = mmr_topk(store, query, k=fetch_k, fetch_k=fetch_k)
    chunks = [c for c in chunks if c.score >= score_threshold]
    chunks = apply_version_preference(chunks)
    return chunks[:k]
