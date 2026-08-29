"""Phase 4: compare fixed-size vs recursive chunking at several sizes/overlaps.

Isolates the chunking variable by holding the embedding model fixed (a small, fast
sentence-transformer) and measuring Recall@5 / Precision@5 against the evaluation
dataset's expected_sources. Results are written to
data/processed/chunking_experiments/results.csv and printed as a table.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.chunking.chunker import ChunkConfig, chunk_documents
from src.evaluation.eval_utils import load_eval_dataset, retrievable_questions, retrieved_sources
from src.evaluation.retrieval_metrics import precision_at_k, recall_at_k
from src.ingestion.loader import load_knowledge_base
from src.retrieval.retriever import similarity_topk
from src.retrieval.vector_store import build_index
from src.utils.config import EVALUATION_DATA_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

EXPERIMENT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
K = 5

# 150/300 are included alongside the master-prompt-suggested 500/800/1200 because this
# knowledge base's sections are naturally short (median 231 chars, 94.9% <= 500 chars,
# see DEVELOPMENT_LOG.md Phase 4) -- 500/800/1200 barely split anything, so without a
# smaller size the experiment would show no variation at all. 150/300 actually fragment
# some sections, which is the interesting comparison: does splitting a coherent policy
# paragraph mid-thought hurt retrieval?
CONFIGS = [
    ChunkConfig(strategy="recursive", chunk_size=150, chunk_overlap=25),
    ChunkConfig(strategy="recursive", chunk_size=300, chunk_overlap=45),
    ChunkConfig(strategy="recursive", chunk_size=500, chunk_overlap=75),
    ChunkConfig(strategy="recursive", chunk_size=800, chunk_overlap=120),
    ChunkConfig(strategy="recursive", chunk_size=1200, chunk_overlap=180),
    ChunkConfig(strategy="fixed", chunk_size=150, chunk_overlap=25),
    ChunkConfig(strategy="fixed", chunk_size=300, chunk_overlap=45),
    ChunkConfig(strategy="fixed", chunk_size=500, chunk_overlap=75),
    ChunkConfig(strategy="fixed", chunk_size=800, chunk_overlap=120),
    ChunkConfig(strategy="fixed", chunk_size=1200, chunk_overlap=180),
]


def evaluate_config(config: ChunkConfig, section_docs, questions) -> dict:
    chunks = chunk_documents(section_docs, config)
    start = time.time()
    store = build_index(chunks, EXPERIMENT_EMBEDDING_MODEL)
    build_seconds = time.time() - start

    recalls, precisions = [], []
    for q in questions:
        retrieved = similarity_topk(store, q["question"], k=K)
        sources = retrieved_sources(retrieved)
        recalls.append(recall_at_k(sources, q["expected_sources"]))
        precisions.append(precision_at_k(sources, q["expected_sources"]))

    return {
        "config": config.name,
        "strategy": config.strategy,
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "num_chunks": len(chunks),
        "avg_chunk_chars": round(sum(len(c.page_content) for c in chunks) / len(chunks), 1),
        f"recall@{K}": round(sum(recalls) / len(recalls), 4),
        f"precision@{K}": round(sum(precisions) / len(precisions), 4),
        "index_build_seconds": round(build_seconds, 2),
    }


def main() -> None:
    section_docs = load_knowledge_base(RAW_DATA_DIR)
    logger.info("Loaded %d section-level documents from the knowledge base", len(section_docs))

    dataset = load_eval_dataset(EVALUATION_DATA_DIR / "eval_dataset.json")
    questions = retrievable_questions(dataset)
    logger.info(
        "%d/%d eval questions have expected_sources and are used for this experiment",
        len(questions),
        len(dataset),
    )

    results = [evaluate_config(cfg, section_docs, questions) for cfg in CONFIGS]
    for r in results:
        logger.info("Done: %s -> recall@%d=%.3f", r["config"], K, r[f"recall@{K}"])

    df = pd.DataFrame(results).sort_values(f"recall@{K}", ascending=False)
    out_dir = PROCESSED_DATA_DIR / "chunking_experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "results.csv", index=False)

    print(df.to_string(index=False))
    best = df.iloc[0]
    print(
        f"\nBest config by Recall@{K}: {best['config']} "
        f"(Recall@{K}={best[f'recall@{K}']:.3f}, Precision@{K}={best[f'precision@{K}']:.3f})"
    )


if __name__ == "__main__":
    main()
