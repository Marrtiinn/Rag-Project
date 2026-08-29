"""Build the user-facing citation list directly from retrieved-chunk metadata.

Citations are never parsed out of the LLM's free-text answer — they come only from what was
actually retrieved, so a citation can never name a source the system didn't really use.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.retrieval.retriever import RetrievedChunk


@dataclass(frozen=True)
class Citation:
    title: str
    section: str
    source: str
    status: str
    score: float


def build_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    """De-duplicated, in first-seen order (chunks are already ranked by relevance)."""
    seen: set[tuple[str, str]] = set()
    citations: list[Citation] = []
    for chunk in chunks:
        meta = chunk.document.metadata
        key = (meta.get("source", ""), meta.get("section", ""))
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            Citation(
                title=meta.get("title", meta.get("source", "Unknown")),
                section=meta.get("section", ""),
                source=meta.get("source", ""),
                status=meta.get("status", "current"),
                score=round(chunk.score, 4),
            )
        )
    return citations


def format_citations(citations: list[Citation]) -> str:
    lines = []
    for i, c in enumerate(citations, start=1):
        suffix = " (deprecated)" if c.status == "deprecated" else ""
        lines.append(f"[{i}] {c.title} — {c.section}{suffix}")
    return "\n".join(lines)
