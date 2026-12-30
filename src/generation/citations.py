"""Turns the passage markers in an answer into the user-facing source list.

The LLM ends each statement with the number of the passage it used, e.g. "[2]". Only those
passages are cited. A number that does not match a retrieved passage is removed, so an
answer cannot cite a source the LLM was not given.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from src.retrieval.retriever import RetrievedChunk

_MARKER_RE = re.compile(r"[ \t]*\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass(frozen=True)
class Citation:
    title: str
    section: str
    source: str
    status: str
    score: float


def resolve_citations(
    answer: str, chunks: list[RetrievedChunk]
) -> tuple[str, list[Citation], list[RetrievedChunk]]:
    """Returns (answer, citations, used_chunks).

    Markers are renumbered to match the citation list: chunks of the same section share one
    citation, and citations are numbered in the order the answer uses them.
    """
    citations: list[Citation] = []
    numbers: dict[tuple[str, str], int] = {}
    used: list[RetrievedChunk] = []

    def replace(match: re.Match) -> str:
        shown: list[int] = []
        for passage in (int(n) for n in match[1].split(",")):
            if not 1 <= passage <= len(chunks):
                continue
            chunk = chunks[passage - 1]
            meta = chunk.document.metadata
            key = (meta.get("source", ""), meta.get("section", ""))
            if key not in numbers:
                citations.append(
                    Citation(
                        title=meta.get("title", meta.get("source", "Unknown")),
                        section=meta.get("section", ""),
                        source=meta.get("source", ""),
                        status=meta.get("status", "current"),
                        score=round(chunk.score, 4),
                    )
                )
                numbers[key] = len(citations)
            if not any(chunk is u for u in used):
                used.append(chunk)
            if numbers[key] not in shown:
                shown.append(numbers[key])
        return " " + "".join(f"[{n}]" for n in shown) if shown else ""

    return _MARKER_RE.sub(replace, answer).strip(), citations, used


def strip_markers(answer: str) -> str:
    return _MARKER_RE.sub("", answer).strip()


def format_citations(citations: list[Citation]) -> str:
    lines = []
    for i, c in enumerate(citations, start=1):
        suffix = " (deprecated)" if c.status == "deprecated" else ""
        lines.append(f"[{i}] {c.title} — {c.section}{suffix}")
    return "\n".join(lines)
