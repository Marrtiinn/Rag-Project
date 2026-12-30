"""LLM-as-judge scoring of generated answers."""
from __future__ import annotations

import json
import re
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from src.generation.citations import strip_markers
from src.generation.llm_utils import invoke_with_retry
from src.retrieval.retriever import RetrievedChunk

_PROMPT_DIR = Path(__file__).resolve().parent.parent / "generation" / "prompt_templates"
JUDGE_SYSTEM_PROMPT = (_PROMPT_DIR / "judge_prompt.txt").read_text(encoding="utf-8")

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _context_text(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(c.document.page_content for c in chunks)


SCORES = ("faithfulness", "answer_relevance", "context_relevance", "correctness")


def judge_answer(
    judge_llm: BaseChatModel, question: str, chunks: list[RetrievedChunk], answer: str, expected_answer: str
) -> dict:
    """Returns the four SCORES as floats, "declined" (bool) and "rationale" (str). An
    unreadable judge reply gives None scores, so one bad reply does not stop a batch."""
    user_message = (
        f"Retrieved context:\n{_context_text(chunks)}\n\n"
        f"Customer question: {question}\n\n"
        f"Assistant answer: {strip_markers(answer)}\n\n"
        f"Reference answer: {expected_answer}"
    )
    raw = invoke_with_retry(
        judge_llm, [SystemMessage(content=JUDGE_SYSTEM_PROMPT), HumanMessage(content=user_message)]
    )
    try:
        parsed = json.loads(_JSON_RE.search(raw).group(0))
        return {
            **{name: float(parsed[name]) for name in SCORES},
            "declined": parsed["declined"] is True,
            "rationale": parsed.get("rationale", ""),
        }
    except (AttributeError, KeyError, TypeError, ValueError):
        return {**dict.fromkeys(SCORES), "declined": False, "rationale": f"PARSE_FAILURE: {raw[:200]}"}
