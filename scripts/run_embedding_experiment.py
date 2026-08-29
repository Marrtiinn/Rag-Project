"""Phase 5: compare candidate HuggingFace embedding models on the winning chunk config
(recursive, chunk_size=300, chunk_overlap=45 — see Phase 4 in DEVELOPMENT_LOG.md).

Measures Recall@5 / Precision@5 against the evaluation dataset, plus embedding dimension
and wall-clock time to embed the whole corpus, so the choice weighs quality against
speed/size rather than picking the most popular model by default.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.chunking.chunker import ChunkConfig, chunk_documents
from src.embeddings.embedder import get_embedder
from src.evaluation.eval_utils import load_eval_dataset, retrievable_questions, retrieved_sources
from src.evaluation.retrieval_metrics import precision_at_k, recall_at_k
from src.ingestion.loader import load_knowledge_base
from src.retrieval.retriever import similarity_topk
from src.retrieval.vector_store import build_index
from src.utils.config import EVALUATION_DATA_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

WINNING_CHUNK_CONFIG = ChunkConfig(strategy="recursive", chunk_size=300, chunk_overlap=45)
K = 5

CANDIDATE_MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5",
    "sentence-transformers/all-mpnet-base-v2",
]


def evaluate_model(model_name: str, chunks, questions) -> dict:
    embedder = get_embedder(model_name)
    dim = len(embedder.embed_query("dimension probe"))

    start = time.time()
    store = build_index(chunks, model_name)
    embed_seconds = time.time() - start

    recalls, precisions = [], []
    for q in questions:
        retrieved = similarity_topk(store, q["question"], k=K)
        sources = retrieved_sources(retrieved)
        recalls.append(recall_at_k(sources, q["expected_sources"]))
        precisions.append(precision_at_k(sources, q["expected_sources"]))

    return {
        "model": model_name,
        "embedding_dim": dim,
        f"recall@{K}": round(sum(recalls) / len(recalls), 4),
        f"precision@{K}": round(sum(precisions) / len(precisions), 4),
        "corpus_embed_seconds": round(embed_seconds, 2),
    }


def main() -> None:
    section_docs = load_knowledge_base(RAW_DATA_DIR)
    chunks = chunk_documents(section_docs, WINNING_CHUNK_CONFIG)
    logger.info("Chunked corpus into %d chunks using %s", len(chunks), WINNING_CHUNK_CONFIG.name)

    dataset = load_eval_dataset(EVALUATION_DATA_DIR / "eval_dataset.json")
    questions = retrievable_questions(dataset)

    results = []
    for model_name in CANDIDATE_MODELS:
        logger.info("Evaluating embedding model: %s", model_name)
        result = evaluate_model(model_name, chunks, questions)
        results.append(result)
        logger.info("Done: %s -> recall@%d=%.3f, dim=%d, embed_time=%.2fs",
                     model_name, K, result[f"recall@{K}"], result["embedding_dim"], result["corpus_embed_seconds"])

    df = pd.DataFrame(results).sort_values(f"recall@{K}", ascending=False)
    out_dir = PROCESSED_DATA_DIR / "embedding_experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "results.csv", index=False)

    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
