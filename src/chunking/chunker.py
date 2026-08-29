"""Chunking strategies compared in Phase 4: fixed-size vs recursive character splitting."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter


@dataclass(frozen=True)
class ChunkConfig:
    strategy: str  # "fixed" | "recursive"
    chunk_size: int
    chunk_overlap: int

    @property
    def name(self) -> str:
        return f"{self.strategy}_{self.chunk_size}_{self.chunk_overlap}"


def _make_splitter(config: ChunkConfig):
    if config.strategy == "recursive":
        return RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
    if config.strategy == "fixed":
        return CharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separator=" ",
        )
    raise ValueError(f"Unknown chunking strategy: {config.strategy!r}")


def chunk_documents(documents: list[Document], config: ChunkConfig) -> list[Document]:
    """Split section-level Documents into chunk-level Documents, each with a chunk_id.

    chunk_id is per-source-file and sequential (e.g. 'refund_policy_v2_001') so it stays
    stable and readable regardless of chunking strategy.
    """
    splitter = _make_splitter(config)
    chunks: list[Document] = []
    counters: dict[str, int] = {}
    for doc in documents:
        source = doc.metadata.get("source", "unknown")
        stem = Path(source).stem
        for piece in splitter.split_text(doc.page_content):
            counters[source] = counters.get(source, 0) + 1
            chunk_metadata = {
                **doc.metadata,
                "chunk_id": f"{stem}_{counters[source]:03d}",
                "chunking_strategy": config.strategy,
                "chunk_size": config.chunk_size,
                "chunk_overlap": config.chunk_overlap,
            }
            chunks.append(Document(page_content=piece, metadata=chunk_metadata))
    return chunks
