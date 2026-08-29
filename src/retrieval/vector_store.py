"""Build, save, load, and rebuild the persistent FAISS index."""
from __future__ import annotations

from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document

from src.embeddings.embedder import get_embedder


def build_index(documents: list[Document], embedding_model: str) -> FAISS:
    """Embed every chunk and build a fresh in-memory FAISS index (cosine distance)."""
    embedder = get_embedder(embedding_model)
    return FAISS.from_documents(documents, embedder, distance_strategy=DistanceStrategy.COSINE)


def save_index(index: FAISS, index_dir: Path) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    index.save_local(str(index_dir))


def load_index(index_dir: Path, embedding_model: str) -> FAISS:
    """Load a previously persisted index without re-embedding the whole corpus.

    allow_dangerous_deserialization=True is safe here because the index is one we built
    ourselves and persisted locally, not one loaded from an untrusted source.
    """
    embedder = get_embedder(embedding_model)
    return FAISS.load_local(str(index_dir), embedder, allow_dangerous_deserialization=True)


def load_or_build_index(
    documents: list[Document], embedding_model: str, index_dir: Path, rebuild: bool = False
) -> FAISS:
    """The mechanism the app/scripts use at startup: reuse a persisted index unless
    rebuild=True or none exists yet."""
    if not rebuild and (index_dir / "index.faiss").exists():
        return load_index(index_dir, embedding_model)
    index = build_index(documents, embedding_model)
    save_index(index, index_dir)
    return index
