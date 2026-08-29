"""Text cleaning applied to document bodies before chunking."""
from __future__ import annotations

import re

_WHITESPACE_RE = re.compile(r"[ \t]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Normalize whitespace without touching markdown structure (headers, tables, lists)."""
    text = text.replace("\r\n", "\n")
    text = _WHITESPACE_RE.sub(" ", text)
    text = _BLANK_LINES_RE.sub("\n\n", text)
    return text.strip()
