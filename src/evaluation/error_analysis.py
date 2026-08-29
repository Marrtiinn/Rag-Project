"""Phase 13: classify each generation-eval result into a failure type (or no issue), so
error analysis is a reproducible function over real eval output, not a hand-picked story.
"""
from __future__ import annotations

import ast

FAITHFULNESS_THRESHOLD = 0.7
RELEVANCE_THRESHOLD = 0.7
# out_of_domain/no_answer_exists must hard-guardrail; ambiguous should instead get a
# clarifying question in prose (see scripts/run_generation_eval.py for why these differ).
HARD_GUARDRAIL_CATEGORIES = {"out_of_domain", "no_answer_exists"}
CLARIFICATION_CATEGORY = "ambiguous"


def _asked_for_clarification(answer: str) -> bool:
    lowered = str(answer).lower()
    return "?" in str(answer) or any(
        phrase in lowered for phrase in ("could you clarify", "which one", "do you mean", "can you specify", "let me know which")
    )


def _as_list(value) -> list:
    """CSV round-tripping turns list columns into their string repr; parse them back."""
    if isinstance(value, list):
        return value
    if value is None or (isinstance(value, float)):  # NaN
        return []
    try:
        parsed = ast.literal_eval(value)
        return parsed if isinstance(parsed, list) else []
    except (ValueError, SyntaxError):
        return []


def classify_row(row: dict) -> list[str]:
    """Returns a list of failure-type labels (a row can have more than one), or [] if the
    row shows no detected issue."""
    failures: list[str] = []
    category = row.get("category")
    expected_sources = _as_list(row.get("expected_sources"))
    retrieved_sources = _as_list(row.get("retrieved_sources"))
    citation_sources = _as_list(row.get("citation_sources"))
    guardrail = row.get("guardrail_triggered")
    guardrail_active = bool(guardrail) and str(guardrail).lower() not in ("none", "nan", "")

    if category in HARD_GUARDRAIL_CATEGORIES and not guardrail_active:
        failures.append("Guardrail Failure (should have declined but answered)")

    if category == CLARIFICATION_CATEGORY and not guardrail_active and not _asked_for_clarification(row.get("answer")):
        failures.append("Guardrail Failure (should have asked for clarification)")

    if category not in HARD_GUARDRAIL_CATEGORIES and category != CLARIFICATION_CATEGORY and expected_sources and guardrail_active:
        failures.append("Guardrail Over-Triggering (should have answered but declined)")

    if expected_sources and not guardrail_active:
        overlap = set(retrieved_sources) & set(expected_sources)
        if not overlap:
            failures.append("Retrieval Failure (no expected source retrieved)")
        elif len(overlap) < len(set(expected_sources)):
            failures.append("Missing Context (only some expected sources retrieved)")

        if overlap and not (set(citation_sources) & set(expected_sources)):
            failures.append("Wrong Citation (correct source retrieved but not cited)")

    faithfulness = row.get("faithfulness")
    if faithfulness is not None and faithfulness == faithfulness and faithfulness < FAITHFULNESS_THRESHOLD:
        failures.append(f"Possible Hallucination (faithfulness={faithfulness})")

    answer_relevance = row.get("answer_relevance")
    if answer_relevance is not None and answer_relevance == answer_relevance and answer_relevance < RELEVANCE_THRESHOLD:
        failures.append(f"Incomplete/Irrelevant Answer (answer_relevance={answer_relevance})")

    return failures


def root_cause_and_fix(failure_type: str) -> tuple[str, str]:
    mapping = {
        "Retrieval Failure": (
            "Embedding similarity did not surface the expected document for this phrasing.",
            "Add the missing phrasing/synonym to the eval set's expected paraphrases, or "
            "revisit chunk boundaries for that section.",
        ),
        "Missing Context": (
            "Multi-document question only partially matched in the retrieved Top-K.",
            "Increase K for multi-document-flagged questions, or add cross-references between "
            "related sections at ingestion time.",
        ),
        "Guardrail Failure": (
            "Relevance score threshold or LLM self-decline did not catch this case.",
            "Lower RETRIEVAL_SCORE_THRESHOLD or strengthen the sentinel instruction for this "
            "question pattern.",
        ),
        "Guardrail Over-Triggering": (
            "Relevance score threshold too strict for a legitimately answerable question.",
            "Raise RETRIEVAL_SCORE_THRESHOLD slightly or inspect why similarity scored low for "
            "a genuinely relevant match.",
        ),
        "Wrong Citation": (
            "Citation de-duplication or ranking dropped the source before it reached the cited list.",
            "Review citation de-duplication logic in src/generation/citations.py for this metadata combination.",
        ),
        "Possible Hallucination": (
            "LLM answer included a claim the judge could not map back to the retrieved context.",
            "Tighten the system prompt's grounding instruction further, or inspect this specific "
            "context/question pair manually.",
        ),
        "Incomplete/Irrelevant Answer": (
            "LLM answer did not fully address the question despite relevant context being retrieved.",
            "Review prompt phrasing for this question type; consider few-shot examples for "
            "multi-part questions.",
        ),
    }
    for key, value in mapping.items():
        if failure_type.startswith(key):
            return value
    return ("Unclassified.", "Manual review needed.")
