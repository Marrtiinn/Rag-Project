"""Prompt construction. The system prompt text lives in prompt_templates/system_prompt.txt,
kept separate from this orchestration code so it can be reviewed/edited without touching logic.
"""
from __future__ import annotations

from pathlib import Path

from src.retrieval.retriever import RetrievedChunk

_PROMPT_DIR = Path(__file__).resolve().parent / "prompt_templates"
SYSTEM_PROMPT = (_PROMPT_DIR / "system_prompt.txt").read_text(encoding="utf-8")

INSUFFICIENT_CONTEXT_SENTINEL = "INSUFFICIENT_CONTEXT"
INSUFFICIENT_INFO_MESSAGE = (
    "I couldn't find sufficient information in the provided knowledge base to answer this question."
)


def build_context(chunks: list[RetrievedChunk]) -> str:
    """Numbered context block; each passage carries its status so the LLM can apply the
    current-vs-deprecated instruction in the system prompt."""
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk.document.metadata
        status = meta.get("status", "current")
        blocks.append(
            f"[{i}] {meta.get('title', meta.get('source'))} — {meta.get('section', '')} "
            f"(status: {status})\n{chunk.document.page_content}"
        )
    return "\n\n".join(blocks)


def build_user_message(question: str, chunks: list[RetrievedChunk]) -> str:
    context = build_context(chunks)
    return f"Context:\n{context}\n\nCustomer question: {question}"
