"""Phase 6: build the production FAISS index using the evidence-based configuration
chosen in Phases 4-5 (recursive chunking, size=300/overlap=45, all-MiniLM-L6-v2 embeddings)
and persist it to disk so the app/API don't have to rebuild it on every startup.

Usage:
    python scripts/build_index.py            # build only if no index exists yet
    python scripts/build_index.py --rebuild  # force a full rebuild
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.chunking.chunker import ChunkConfig, chunk_documents
from src.ingestion.loader import load_knowledge_base
from src.retrieval.vector_store import load_or_build_index
from src.utils.config import Config, RAW_DATA_DIR
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

PRODUCTION_CHUNK_CONFIG = ChunkConfig(strategy="recursive", chunk_size=300, chunk_overlap=45)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true", help="Force rebuilding the index")
    args = parser.parse_args()

    config = Config.load()

    section_docs = load_knowledge_base(RAW_DATA_DIR)
    chunks = chunk_documents(section_docs, PRODUCTION_CHUNK_CONFIG)
    logger.info(
        "Loaded %d sections -> %d chunks (%s) from %s",
        len(section_docs), len(chunks), PRODUCTION_CHUNK_CONFIG.name, RAW_DATA_DIR,
    )

    start = time.time()
    index = load_or_build_index(
        chunks, config.embedding_model, config.faiss_index_dir, rebuild=args.rebuild
    )
    elapsed = time.time() - start

    action = "Rebuilt" if args.rebuild else "Loaded or built"
    logger.info("%s FAISS index at %s in %.2fs", action, config.faiss_index_dir, elapsed)
    logger.info("Index contains %d vectors", index.index.ntotal)


if __name__ == "__main__":
    main()
