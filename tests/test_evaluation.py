from __future__ import annotations

import json

import pytest

from src.evaluation.abstention import UNANSWERABLE_CATEGORIES, abstention_metrics
from src.evaluation.error_analysis import classify_row
from src.evaluation.eval_utils import load_eval_dataset
from src.evaluation.generation_metrics import SCORES, judge_answer
from src.generation.llm_utils import QuotaExhaustedError, invoke_with_retry
from src.utils.config import EVALUATION_DATA_DIR, RAW_DATA_DIR


def _rows(**counts):
    rows = []
    for name, (category, abstained) in {
        "answered": ("easy", False), "wrongly_declined": ("easy", True),
        "declined": ("out_of_domain", True), "missed": ("no_answer_exists", False),
        "ambiguous": ("ambiguous", False),
    }.items():
        rows += [{"category": category, "abstained": abstained}] * counts.get(name, 0)
    return rows


def test_abstention_metrics():
    metrics = abstention_metrics(_rows(answered=6, wrongly_declined=2, declined=1, missed=1, ambiguous=5))
    assert metrics["questions"] == 10
    assert metrics["abstention_accuracy"] == 0.7
    assert metrics["unanswerable_declined"] == "1/2"
    assert metrics["answerable_declined_rate"] == 0.25


def test_abstention_metrics_with_no_unanswerable_questions():
    metrics = abstention_metrics(_rows(answered=1))
    assert metrics["abstention_accuracy"] == 1.0
    assert metrics["unanswerable_declined_rate"] is None


def test_heldout_set_is_valid_and_separate_from_the_dev_set():
    dev = load_eval_dataset(EVALUATION_DATA_DIR / "eval_dataset.json")
    heldout = load_eval_dataset(EVALUATION_DATA_DIR / "heldout_dataset.json")
    files = {p.name for p in RAW_DATA_DIR.rglob("*.md")}
    assert len({q["id"] for q in dev + heldout}) == len(dev) + len(heldout)
    assert not {q["question"].lower() for q in dev} & {q["question"].lower() for q in heldout}
    for question in heldout:
        assert set(question["expected_sources"]) <= files
        assert bool(question["expected_sources"]) != (question["category"] in UNANSWERABLE_CATEGORIES)


def test_judge_reply_is_parsed(mock_llm_factory):
    reply = {**dict.fromkeys(SCORES, 1), "declined": True, "rationale": "r"}
    llm = mock_llm_factory("```json\n" + json.dumps(reply) + "\n```")
    assert judge_answer(llm, "q", [], "a [1]", "e") == {**dict.fromkeys(SCORES, 1.0), "declined": True, "rationale": "r"}
    assert "[1]" not in llm.calls[0][1].content


@pytest.mark.parametrize("reply", ["no json", "{bad}", '{"faithfulness": 1}'])
def test_unreadable_judge_reply_gives_no_scores(mock_llm_factory, reply):
    result = judge_answer(mock_llm_factory(reply), "q", [], "a", "e")
    assert result["faithfulness"] is None and result["rationale"].startswith("PARSE_FAILURE")


class _FailingLLM:
    def __init__(self, message):
        self.message, self.calls = message, 0

    def invoke(self, messages):
        self.calls += 1
        raise RuntimeError(self.message)


def test_daily_quota_is_not_retried():
    llm = _FailingLLM("429 GenerateRequestsPerDayPerProjectPerModel-FreeTier limit: 20")
    with pytest.raises(QuotaExhaustedError):
        invoke_with_retry(llm, [], base_delay=0)
    assert llm.calls == 1


def test_other_errors_are_retried():
    llm = _FailingLLM("429 GenerateRequestsPerMinute")
    with pytest.raises(RuntimeError):
        invoke_with_retry(llm, [], max_retries=3, base_delay=0)
    assert llm.calls == 3


def test_error_analysis_uses_the_abstained_column():
    row = {"category": "no_answer_exists", "abstained": "True", "expected_sources": "[]"}
    assert classify_row(row) == []
    assert classify_row({**row, "abstained": "False"}) == ["Guardrail Failure (should have declined but answered)"]
