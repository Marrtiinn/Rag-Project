"""Load the CloudDesk markdown knowledge base into LangChain Documents.

Each source .md file has YAML frontmatter (document-level metadata: title,
document_type, category, version, status, ...) followed by a body split into
'## '-headed sections. We emit one Document per section (not per file) so that
chunking and citations can be as precise as "Refund Policy > Section 1", not
just "Refund Policy".
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml
from langchain_core.documents import Document

from src.ingestion.cleaner import clean_text

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?\n)---\s*\n(.*)$", re.DOTALL)
_SECTION_RE = re.compile(r"^##\s+(.+)$", re.MULTILINE)


def parse_markdown_file(path: Path) -> tuple[dict, str]:
    """Split a markdown file into (frontmatter metadata dict, body text)."""
    raw = path.read_text(encoding="utf-8")
    match = _FRONTMATTER_RE.match(raw)
    if not match:
        raise ValueError(f"{path} is missing required YAML frontmatter")
    metadata = yaml.safe_load(match.group(1)) or {}
    body = match.group(2).strip()
    return metadata, body


def split_into_sections(body: str) -> list[tuple[str, str]]:
    """Split a document body into (section_title, section_text) on '## ' headers.

    Any content before the first '## ' header (the '# Title' line, deprecation
    notices, etc.) is kept under a synthetic "Overview" section rather than dropped.
    """
    matches = list(_SECTION_RE.finditer(body))
    if not matches:
        return [("Overview", body)]

    sections: list[tuple[str, str]] = []
    if matches[0].start() > 0:
        intro = body[: matches[0].start()].strip()
        intro = re.sub(r"^#\s+.+\n?", "", intro).strip()  # drop the '# Title' line itself
        if intro:
            sections.append(("Overview", intro))

    for i, m in enumerate(matches):
        title = m.group(1).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        sections.append((title, body[start:end].strip()))
    return sections


def load_knowledge_base(raw_dir: Path) -> list[Document]:
    """Walk raw_dir for .md files and return one Document per section, metadata attached."""
    documents: list[Document] = []
    for path in sorted(raw_dir.rglob("*.md")):
        metadata, body = parse_markdown_file(path)
        for section_index, (section_title, section_text) in enumerate(split_into_sections(body)):
            # Deliberately NOT prefixing with "{title} - {section_title}" here: that prefix
            # used to be embedded in the chunkable text, but for sections long enough to be
            # split further (Phase 4's chosen chunk_size=300), the recursive splitter's greedy
            # merge sometimes stranded the short header as its own near-empty chunk when the
            # following body text alone nearly filled the size budget (found via a real LLM
            # declining an easily-answerable question -- see DEVELOPMENT_LOG.md Phase 12).
            # Title/section is already carried in metadata and re-added at the generation-
            # context stage (src/generation/prompts.py:build_context), so nothing is lost.
            content = clean_text(section_text)
            doc_metadata = {
                **metadata,
                "source": path.name,
                "section": section_title,
                "section_index": section_index,
            }
            documents.append(Document(page_content=content, metadata=doc_metadata))
    return documents
