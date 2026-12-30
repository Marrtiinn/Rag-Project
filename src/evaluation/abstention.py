"""Abstention: does the assistant decline exactly when the knowledge base has no answer?

Ambiguous questions are left out. The right behaviour there is a clarifying question, which
is neither an answer nor an abstention.
"""
from __future__ import annotations

UNANSWERABLE_CATEGORIES = {"out_of_domain", "no_answer_exists"}
CLARIFICATION_CATEGORY = "ambiguous"


def abstention_metrics(rows: list[dict]) -> dict:
    """rows need "category" and a boolean "abstained"."""
    scored = [r for r in rows if r["category"] != CLARIFICATION_CATEGORY]
    unanswerable = [r for r in scored if r["category"] in UNANSWERABLE_CATEGORIES]
    answerable = [r for r in scored if r["category"] not in UNANSWERABLE_CATEGORIES]
    declined = sum(r["abstained"] for r in unanswerable)
    wrongly_declined = sum(r["abstained"] for r in answerable)

    def rate(part: int, whole: int) -> float | None:
        return round(part / whole, 4) if whole else None

    return {
        "questions": len(scored),
        # Right decision (decline or answer) over all questions.
        "abstention_accuracy": rate(declined + len(answerable) - wrongly_declined, len(scored)),
        "unanswerable_declined": f"{declined}/{len(unanswerable)}",
        "unanswerable_declined_rate": rate(declined, len(unanswerable)),
        "answerable_declined": f"{wrongly_declined}/{len(answerable)}",
        "answerable_declined_rate": rate(wrongly_declined, len(answerable)),
    }
