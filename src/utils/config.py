"""Central configuration loaded from environment variables / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
EVALUATION_DATA_DIR = PROJECT_ROOT / "data" / "evaluation"


def _get_setting(name: str, default: str | None = None) -> str | None:
    """Checks os.environ (populated from .env locally) first, then falls back to
    st.secrets. Streamlit Community Cloud's secrets manager does NOT expose configured
    secrets as OS environment variables the way a local .env does, so without this
    fallback GEMINI_API_KEY/OPENAI_API_KEY would silently appear unset there even after
    being entered correctly in the app's Secrets settings.
    """
    value = os.getenv(name)
    if value:
        return value
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return default


@dataclass(frozen=True)
class Config:
    llm_provider: str
    gemini_api_key: str | None
    openai_api_key: str | None
    embedding_model: str
    faiss_index_dir: Path
    retrieval_top_k: int
    retrieval_score_threshold: float

    @classmethod
    def load(cls) -> "Config":
        return cls(
            llm_provider=(_get_setting("LLM_PROVIDER", "gemini") or "gemini").lower(),
            gemini_api_key=_get_setting("GEMINI_API_KEY"),
            openai_api_key=_get_setting("OPENAI_API_KEY"),
            # Default matches the Phase 5 evidence-based choice (see DEVELOPMENT_LOG.md) --
            # used only if EMBEDDING_MODEL is set nowhere at all.
            embedding_model=_get_setting("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
            faiss_index_dir=PROJECT_ROOT
            / (_get_setting("FAISS_INDEX_DIR", "data/processed/faiss_index") or "data/processed/faiss_index"),
            retrieval_top_k=int(_get_setting("RETRIEVAL_TOP_K", "5") or "5"),
            retrieval_score_threshold=float(_get_setting("RETRIEVAL_SCORE_THRESHOLD", "0.35") or "0.35"),
        )
