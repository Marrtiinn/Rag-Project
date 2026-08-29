"""Shared helpers for loading the evaluation dataset and scoring retrieval output."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.retrieval.retriever import RetrievedChunk


def load_eval_dataset(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def retrievable_questions(dataset: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Questions with at least one expected source — the subset Recall@K/Precision@K
    apply to. Ambiguous / out-of-domain / no-answer-exists questions are excluded here
    and evaluated separately as guardrail behavior instead."""
    return [q for q in dataset if q.get("expected_sources")]


def retrieved_sources(chunks: list[RetrievedChunk]) -> list[str]:
    return [c.document.metadata.get("source", "") for c in chunks]
