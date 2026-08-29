from __future__ import annotations

import pytest

from src.evaluation.retrieval_metrics import precision_at_k, recall_at_k


def test_recall_at_k_full_hit():
    assert recall_at_k(["a.md", "b.md"], ["a.md"]) == 1.0


def test_recall_at_k_partial_hit_multi_source():
    assert recall_at_k(["a.md", "c.md"], ["a.md", "b.md"]) == 0.5


def test_recall_at_k_no_hit():
    assert recall_at_k(["c.md"], ["a.md"]) == 0.0


def test_recall_at_k_raises_on_no_expected_sources():
    with pytest.raises(ValueError):
        recall_at_k(["a.md"], [])


def test_precision_at_k_basic():
    assert precision_at_k(["a.md", "b.md", "c.md"], ["a.md"]) == pytest.approx(1 / 3)


def test_precision_at_k_empty_retrieved_is_zero():
    assert precision_at_k([], ["a.md"]) == 0.0
