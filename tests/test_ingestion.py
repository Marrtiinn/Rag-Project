from __future__ import annotations

from pathlib import Path

import pytest

from src.ingestion.cleaner import clean_text
from src.ingestion.loader import load_knowledge_base, parse_markdown_file, split_into_sections

SAMPLE_MD = """---
title: Sample Policy
document_type: policy
category: sample
version: v1
status: current
last_updated: 2026-01-01
---

# Sample Policy

Intro paragraph before any section header.

## Section One

Content of section one.

## Section Two

Content of section two.
"""


def test_parse_markdown_file_splits_frontmatter_and_body(tmp_path: Path):
    path = tmp_path / "sample.md"
    path.write_text(SAMPLE_MD, encoding="utf-8")

    metadata, body = parse_markdown_file(path)

    assert metadata["title"] == "Sample Policy"
    assert metadata["document_type"] == "policy"
    assert metadata["status"] == "current"
    assert "# Sample Policy" in body


def test_parse_markdown_file_missing_frontmatter_raises(tmp_path: Path):
    path = tmp_path / "bad.md"
    path.write_text("# No frontmatter here\n\nJust text.", encoding="utf-8")

    with pytest.raises(ValueError):
        parse_markdown_file(path)


def test_split_into_sections_keeps_intro_as_overview(tmp_path: Path):
    path = tmp_path / "sample.md"
    path.write_text(SAMPLE_MD, encoding="utf-8")
    _, body = parse_markdown_file(path)

    sections = split_into_sections(body)

    titles = [s[0] for s in sections]
    assert titles == ["Overview", "Section One", "Section Two"]
    assert "Intro paragraph" in dict(sections)["Overview"]
    assert "Content of section one." in dict(sections)["Section One"]


def test_load_knowledge_base_preserves_metadata_per_section(tmp_path: Path):
    (tmp_path / "sample.md").write_text(SAMPLE_MD, encoding="utf-8")

    docs = load_knowledge_base(tmp_path)

    assert len(docs) == 3  # Overview + Section One + Section Two
    for doc in docs:
        assert doc.metadata["source"] == "sample.md"
        assert doc.metadata["document_type"] == "policy"
        assert doc.metadata["status"] == "current"
    sections = {doc.metadata["section"] for doc in docs}
    assert sections == {"Overview", "Section One", "Section Two"}


def test_load_knowledge_base_reads_multiple_files(tmp_path: Path):
    (tmp_path / "a.md").write_text(SAMPLE_MD, encoding="utf-8")
    (tmp_path / "b.md").write_text(SAMPLE_MD.replace("Sample Policy", "Another Policy"), encoding="utf-8")

    docs = load_knowledge_base(tmp_path)

    sources = {doc.metadata["source"] for doc in docs}
    assert sources == {"a.md", "b.md"}


def test_clean_text_collapses_whitespace_without_touching_markdown():
    dirty = "Title   here\r\n\n\n\nMore   text\nwith a newline"
    cleaned = clean_text(dirty)

    assert "\r" not in cleaned
    assert "\n\n\n" not in cleaned
    assert "Title here" in cleaned
