from __future__ import annotations

from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from src.retrieval.vector_store import build_index

TEST_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@pytest.fixture(scope="session")
def tiny_store():
    """A small, real FAISS index (real embeddings, no LLM involved) shared across tests."""
    docs = [
        Document(
            page_content="Refund Policy — Refund Eligibility Window\n\nCustomers may request a refund within 7 days of the charge date, provided usage is at or below 20% of the ticket quota.",
            metadata={"title": "Refund Policy", "source": "refund_policy_v2.md", "section": "Refund Eligibility Window", "category": "refund", "status": "current"},
        ),
        Document(
            page_content="Refund Policy — Refund Eligibility Window (old)\n\nCustomers may request a refund within 14 days of the charge date.",
            metadata={"title": "Refund Policy", "source": "refund_policy_v1.md", "section": "Refund Eligibility Window", "category": "refund", "status": "deprecated"},
        ),
        Document(
            page_content="Basic Plan — Price\n\nThe Basic plan costs $15 per user per month and includes 3 users.",
            metadata={"title": "Basic Plan", "source": "plan_basic.md", "section": "Price", "category": "plans", "status": "current"},
        ),
    ]
    return build_index(docs, TEST_EMBEDDING_MODEL)


@pytest.fixture
def mock_llm_factory():
    """Returns a factory so each test can control the fake LLM's reply text."""

    def _make(reply_text: str):
        class _FakeLLM:
            def __init__(self):
                self.calls = []

            def invoke(self, messages):
                self.calls.append(messages)
                return SimpleNamespace(content=reply_text)

        return _FakeLLM()

    return _make
