"""Recall@K / Precision@K against the hand-curated evaluation dataset's expected_sources."""
from __future__ import annotations


def recall_at_k(retrieved_sources: list[str], expected_sources: list[str]) -> float:
    """Fraction of expected sources that appear anywhere in the retrieved set.

    Only meaningful for questions that actually have expected_sources (i.e. not
    out-of-domain / no-answer-exists / fully ambiguous questions) — callers should
    filter those out before aggregating.
    """
    if not expected_sources:
        raise ValueError("recall_at_k is undefined for a question with no expected_sources")
    hits = set(retrieved_sources) & set(expected_sources)
    return len(hits) / len(expected_sources)


def precision_at_k(retrieved_sources: list[str], expected_sources: list[str]) -> float:
    if not retrieved_sources:
        return 0.0
    hits = set(retrieved_sources) & set(expected_sources)
    return len(hits) / len(retrieved_sources)
