"""Small retry/backoff wrapper for LLM calls, used by the batch evaluation scripts where
many calls happen in a loop and free-tier rate limits are a real concern."""
from __future__ import annotations

import time

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage

from src.utils.logging_config import get_logger

logger = get_logger(__name__)


class QuotaExhaustedError(RuntimeError):
    """A daily or billing limit was reached. Retrying within minutes cannot help."""


def _is_quota_exhausted(exc: Exception) -> bool:
    text = str(exc)
    return "PerDay" in text or "insufficient_quota" in text


def extract_text(content) -> str:
    """Normalize a LangChain message's .content into plain text.

    Usually a plain str, but gemini-2.5-flash via langchain-google-genai was observed
    (real, reproduced) to sometimes return a LIST of parts instead -- e.g.
    ['INSUFFICIENT_CONTEXT', 'INSUFFICIENT_CONTEXT'], the same short deterministic
    (temperature=0.0) output duplicated across two parts. Naively doing str(content) on
    that list produces "['INSUFFICIENT_CONTEXT', 'INSUFFICIENT_CONTEXT']", which breaks any
    exact-match / startswith check downstream (this broke the INSUFFICIENT_CONTEXT
    guardrail sentinel silently until caught by inspecting a generation-eval result that
    scored 0.0 faithfulness). Handles both str parts and {"text": ...}-shaped dict parts,
    and collapses consecutive exact-duplicate parts rather than concatenating them.
    """
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text", "")))
        deduped: list[str] = []
        for part in parts:
            if not deduped or deduped[-1] != part:
                deduped.append(part)
        return "".join(deduped).strip()
    return str(content).strip()


def invoke_with_retry(
    llm: BaseChatModel, messages: list[BaseMessage], max_retries: int = 4, base_delay: float = 15.0
) -> str:
    """base_delay defaults to 15s because this project's free-tier Gemini key is capped at
    5 requests/minute (confirmed via a real 429 ResourceExhausted response that specified a
    ~48-50s required cooldown) -- a short backoff would just burn through retries uselessly."""
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = llm.invoke(messages)
            return extract_text(response.content)
        except Exception as exc:  # rate limits, transient network errors, etc.
            if _is_quota_exhausted(exc):
                raise QuotaExhaustedError("The LLM provider's daily or billing quota is used up") from exc
            last_exc = exc
            delay = base_delay * (2 ** (attempt - 1))
            logger.warning(
                "LLM call failed (attempt %d/%d): %s -- retrying in %.0fs",
                attempt, max_retries, exc, delay,
            )
            if attempt < max_retries:
                time.sleep(delay)
    raise RuntimeError(f"LLM call failed after {max_retries} attempts") from last_exc
