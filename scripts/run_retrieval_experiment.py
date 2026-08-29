"""Phase 7: Top-K comparison, then baseline-vs-improved retrieval comparison.

Part A: sweep K in {3, 5, 10} with plain similarity Top-K (baseline) to see the
recall/precision tradeoff and pick a production K.

Part B: at the chosen K, compare:
  - baseline: similarity_topk
  - improved: MMR (diversity) + relevance-score floor + version-preference re-ranking
    (drops a deprecated document's chunk when the current version of the same
    category is already present in the retrieved set)

Also specifically checks the two version-conflict questions (C001, C002) to verify the
version-preference logic actually behaves as intended, not just in aggregate.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.chunking.chunker import ChunkConfig, chunk_documents
from src.evaluation.eval_utils import load_eval_dataset, retrievable_questions, retrieved_sources
from src.evaluation.retrieval_metrics import precision_at_k, recall_at_k
from src.ingestion.loader import load_knowledge_base
from src.retrieval.retriever import (
    apply_version_preference,
    mmr_topk,
    retrieve_improved,
    similarity_topk,
    similarity_with_threshold,
)
from src.retrieval.vector_store import build_index
from src.utils.config import Config, EVALUATION_DATA_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

PRODUCTION_CHUNK_CONFIG = ChunkConfig(strategy="recursive", chunk_size=300, chunk_overlap=45)
K_VALUES = [3, 5, 10]


def sweep_top_k(store, questions) -> pd.DataFrame:
    rows = []
    for k in K_VALUES:
        recalls, precisions = [], []
        for q in questions:
            retrieved = similarity_topk(store, q["question"], k=k)
            sources = retrieved_sources(retrieved)
            recalls.append(recall_at_k(sources, q["expected_sources"]))
            precisions.append(precision_at_k(sources, q["expected_sources"]))
        rows.append({
            "k": k,
            "recall@k": round(sum(recalls) / len(recalls), 4),
            "precision@k": round(sum(precisions) / len(precisions), 4),
        })
    return pd.DataFrame(rows)


def compare_baseline_vs_improved(store, questions, k: int, score_threshold: float) -> pd.DataFrame:
    """Ablation over each retrieval-improvement component individually, not just the
    bundled combo, so we only keep components that demonstrably help (per the project
    rule: don't add complexity without measurable benefit)."""
    rows = []
    variants = [
        ("baseline_topk", lambda q: similarity_topk(store, q, k=k)),
        ("topk_plus_version_pref", lambda q: apply_version_preference(similarity_topk(store, q, k=k * 2))[:k]),
        ("threshold_only", lambda q: similarity_with_threshold(store, q, k=k, score_threshold=score_threshold)),
        ("mmr_only", lambda q: mmr_topk(store, q, k=k)),
        ("full_combo_mmr_threshold_versioned", lambda q: retrieve_improved(store, q, k=k, score_threshold=score_threshold)),
    ]
    for label, retrieve_fn in variants:
        recalls, precisions = [], []
        for q in questions:
            retrieved = retrieve_fn(q["question"])
            sources = retrieved_sources(retrieved)
            recalls.append(recall_at_k(sources, q["expected_sources"]))
            precisions.append(precision_at_k(sources, q["expected_sources"]))
        rows.append({
            "strategy": label,
            "recall@k": round(sum(recalls) / len(recalls), 4),
            "precision@k": round(sum(precisions) / len(precisions), 4),
        })
    return pd.DataFrame(rows)


def check_version_conflict_handling(store, dataset, k: int, score_threshold: float) -> None:
    conflict_questions = [q for q in dataset if q["id"] in ("C001", "C002")]
    print("\n--- Version-conflict check (C001, C002) ---")
    for q in conflict_questions:
        baseline_sources = retrieved_sources(similarity_topk(store, q["question"], k=k))
        improved_sources = retrieved_sources(
            retrieve_improved(store, q["question"], k=k, score_threshold=score_threshold)
        )
        print(f"[{q['id']}] {q['question']}")
        print(f"  baseline sources : {baseline_sources}")
        print(f"  improved sources : {improved_sources}")
        print(f"  expected sources : {q['expected_sources']}")
        v1_in_baseline = "refund_policy_v1.md" in baseline_sources
        v1_in_improved = "refund_policy_v1.md" in improved_sources
        print(f"  deprecated v1 present -> baseline: {v1_in_baseline}, improved: {v1_in_improved}")


def main() -> None:
    config = Config.load()
    section_docs = load_knowledge_base(RAW_DATA_DIR)
    chunks = chunk_documents(section_docs, PRODUCTION_CHUNK_CONFIG)
    store = build_index(chunks, config.embedding_model)
    logger.info("Built index: %d chunks, embedding model %s", len(chunks), config.embedding_model)

    dataset = load_eval_dataset(EVALUATION_DATA_DIR / "eval_dataset.json")
    questions = retrievable_questions(dataset)

    print("=== Part A: Top-K sweep (baseline similarity search) ===")
    topk_df = sweep_top_k(store, questions)
    print(topk_df.to_string(index=False))

    chosen_k = config.retrieval_top_k
    print(f"\n=== Part B: baseline vs improved retrieval at K={chosen_k} ===")
    comparison_df = compare_baseline_vs_improved(store, questions, chosen_k, config.retrieval_score_threshold)
    print(comparison_df.to_string(index=False))

    check_version_conflict_handling(store, dataset, chosen_k, config.retrieval_score_threshold)

    out_dir = PROCESSED_DATA_DIR / "retrieval_experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    topk_df.to_csv(out_dir / "topk_sweep.csv", index=False)
    comparison_df.to_csv(out_dir / "baseline_vs_improved.csv", index=False)


if __name__ == "__main__":
    main()
