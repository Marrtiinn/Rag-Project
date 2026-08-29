"""HuggingFace sentence-transformer embedding wrapper.

Model choice is decided empirically in Phase 5 (see notebooks/03_retrieval_evaluation.ipynb
and data/processed/embedding_experiments/) rather than assumed up front.
"""
from __future__ import annotations

from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings


@lru_cache(maxsize=4)
def get_embedder(model_name: str) -> HuggingFaceEmbeddings:
    """Cached so repeated calls with the same model name don't reload the model."""
    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True},
    )
