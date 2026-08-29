"""Regression test for a real bug: gemini-2.5-flash via langchain-google-genai was observed
returning response.content as a list of duplicate parts instead of a plain string, which
silently broke sentinel-based guardrail detection (naive str(list) never matches
.startswith(...)). See src/generation/llm_utils.py:extract_text for the fix.
"""
from __future__ import annotations

from src.generation.llm_utils import extract_text


def test_extract_text_plain_string():
    assert extract_text("hello") == "hello"


def test_extract_text_deduplicates_repeated_list_parts():
    assert extract_text(["INSUFFICIENT_CONTEXT", "INSUFFICIENT_CONTEXT"]) == "INSUFFICIENT_CONTEXT"


def test_extract_text_concatenates_distinct_list_parts():
    assert extract_text(["Part one. ", "Part two."]) == "Part one. Part two."


def test_extract_text_handles_dict_shaped_parts():
    assert extract_text([{"text": "Hello"}, {"text": " world"}]) == "Hello world"


def test_extract_text_strips_whitespace():
    assert extract_text("  padded  \n") == "padded"
