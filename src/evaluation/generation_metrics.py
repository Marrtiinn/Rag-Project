"""Custom LLM-as-judge generation evaluation: faithfulness, answer relevance, context
relevance. Used as the primary evaluation method (see Phase 12 in DEVELOPMENT_LOG.md for why
RAGAS was not the primary path) but structured so a RAGAS-based scorer could be swapped in
behind the same `judge_answer` signature if desired later.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from src.generation.llm_utils import invoke_with_retry
from src.retrieval.retriever import RetrievedChunk

_PROMPT_DIR = Path(__file__).resolve().parent.parent / "generation" / "prompt_templates"
JUDGE_SYSTEM_PROMPT = (_PROMPT_DIR / "judge_prompt.txt").read_text(encoding="utf-8")

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _context_text(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(c.document.page_content for c in chunks)


def judge_answer(
    judge_llm: BaseChatModel, question: str, chunks: list[RetrievedChunk], answer: str
) -> dict:
    """Returns {"faithfulness": float, "answer_relevance": float, "context_relevance": float,
    "rationale": str}. Falls back to a parse-failure marker rather than raising, so one bad
    response doesn't crash a whole batch evaluation run."""
    user_message = (
        f"Retrieved context:\n{_context_text(chunks)}\n\n"
        f"Customer question: {question}\n\n"
        f"Assistant answer: {answer}"
    )
    raw = invoke_with_retry(
        judge_llm, [SystemMessage(content=JUDGE_SYSTEM_PROMPT), HumanMessage(content=user_message)]
    )
    match = _JSON_RE.search(raw)
    if not match:
        return {"faithfulness": None, "answer_relevance": None, "context_relevance": None, "rationale": f"PARSE_FAILURE: {raw[:200]}"}
    try:
        parsed = json.loads(match.group(0))
        return {
            "faithfulness": float(parsed["faithfulness"]),
            "answer_relevance": float(parsed["answer_relevance"]),
            "context_relevance": float(parsed["context_relevance"]),
            "rationale": parsed.get("rationale", ""),
        }
    except (json.JSONDecodeError, KeyError, ValueError) as exc:
        return {"faithfulness": None, "answer_relevance": None, "context_relevance": None, "rationale": f"PARSE_FAILURE: {exc}"}
