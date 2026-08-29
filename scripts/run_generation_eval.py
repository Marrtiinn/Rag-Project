"""Phase 12: generation evaluation over the full eval dataset.

For every question: run the real RAG pipeline (real retrieval, real LLM call), then for
answered (non-guardrail) questions, score faithfulness / answer_relevance / context_relevance
with an LLM-as-judge (same provider). Guardrail-expected questions (ambiguous, out_of_domain,
no_answer_exists) are checked separately: did the pipeline actually trigger a guardrail?

Results are cached in data/evaluation/generation_eval_cache.json keyed by (question, provider,
model) so re-running the script doesn't repeat API calls for unchanged questions -- pass
--no-cache to force fresh calls. A small delay between calls avoids tripping free-tier rate
limits; failed calls retry with exponential backoff (see src/generation/llm_utils.py).

Usage:
    python scripts/run_generation_eval.py [--limit N] [--delay 3.0] [--no-cache]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.chunking.chunker import ChunkConfig, chunk_documents
from src.evaluation.eval_utils import load_eval_dataset, retrieved_sources
from src.evaluation.generation_metrics import judge_answer
from src.generation.llm_client import get_llm
from src.generation.rag_pipeline import answer_question
from src.ingestion.loader import load_knowledge_base
from src.retrieval.vector_store import load_or_build_index
from src.utils.config import Config, EVALUATION_DATA_DIR, RAW_DATA_DIR
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

PRODUCTION_CHUNK_CONFIG = ChunkConfig(strategy="recursive", chunk_size=300, chunk_overlap=45)
CACHE_PATH = EVALUATION_DATA_DIR / "generation_eval_cache.json"
# out_of_domain / no_answer_exists MUST hard-guardrail (low relevance score or LLM sentinel).
# ambiguous is intentionally different: the correct behavior is the LLM asking a clarifying
# question in plain prose (system prompt rule 4), which does NOT set guardrail_triggered --
# that flag only fires for the low_relevance/llm_declined hard branches. So "handled
# correctly" for ambiguous is evaluated separately, via a clarifying-question heuristic.
HARD_GUARDRAIL_CATEGORIES = {"out_of_domain", "no_answer_exists"}
CLARIFICATION_CATEGORY = "ambiguous"


def _asked_for_clarification(answer: str) -> bool:
    lowered = answer.lower()
    return "?" in answer or any(
        phrase in lowered for phrase in ("could you clarify", "which one", "do you mean", "can you specify", "let me know which")
    )


def load_cache() -> dict:
    if CACHE_PATH.exists():
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    return {}


def save_cache(cache: dict) -> None:
    CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Only run the first N questions")
    parser.add_argument(
        "--delay", type=float, default=13.0,
        help="Seconds to sleep between API calls (13s default: this project's free-tier "
        "Gemini key is capped at 5 requests/minute, confirmed via a real 429 response)",
    )
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    config = Config.load()
    llm = get_llm(config)
    cache_key_prefix = f"{config.llm_provider}"

    section_docs = load_knowledge_base(RAW_DATA_DIR)
    chunks = chunk_documents(section_docs, PRODUCTION_CHUNK_CONFIG)
    store = load_or_build_index(chunks, config.embedding_model, config.faiss_index_dir)

    dataset = load_eval_dataset(EVALUATION_DATA_DIR / "eval_dataset.json")
    if args.limit:
        dataset = dataset[: args.limit]

    cache = {} if args.no_cache else load_cache()
    rows = []

    for i, q in enumerate(dataset, start=1):
        cache_key = f"{cache_key_prefix}::{q['id']}::{q['question']}"
        if cache_key in cache:
            logger.info("[%d/%d] %s -- cache hit", i, len(dataset), q["id"])
            rows.append(cache[cache_key])
            continue

        logger.info("[%d/%d] %s: %s", i, len(dataset), q["id"], q["question"])
        result = answer_question(
            q["question"], store, llm, top_k=config.retrieval_top_k, score_threshold=config.retrieval_score_threshold
        )
        time.sleep(args.delay)

        row = {
            "id": q["id"],
            "category": q["category"],
            "question": q["question"],
            "expected_answer": q["expected_answer"],
            "expected_sources": q["expected_sources"],
            "answer": result.answer,
            "guardrail_triggered": result.guardrail_triggered,
            "retrieved_sources": retrieved_sources(result.retrieved_chunks),
            "citation_sources": [c.source for c in result.citations],
            "top_score": round(result.retrieved_chunks[0].score, 4) if result.retrieved_chunks else None,
        }

        if result.guardrail_triggered is None:
            judged = judge_answer(llm, q["question"], result.retrieved_chunks, result.answer)
            row.update(judged)
            time.sleep(args.delay)
        else:
            row.update({"faithfulness": None, "answer_relevance": None, "context_relevance": None, "rationale": ""})

        cache[cache_key] = row
        rows.append(row)
        save_cache(cache)  # incremental save so a crash doesn't lose earlier work

    df = pd.DataFrame(rows)
    out_path = EVALUATION_DATA_DIR / "generation_eval_results.csv"
    df.to_csv(out_path, index=False)
    logger.info("Saved %d results to %s", len(df), out_path)

    print("\n=== Hard guardrail behavior (out_of_domain / no_answer_exists) ===")
    hard = df[df["category"].isin(HARD_GUARDRAIL_CATEGORIES)].copy()
    hard["handled_correctly"] = hard["guardrail_triggered"].notna()
    print(hard.groupby("category")["handled_correctly"].agg(["sum", "count"]).to_string())

    print("\n=== Ambiguous-question handling (clarifying question expected) ===")
    ambiguous = df[df["category"] == CLARIFICATION_CATEGORY].copy()
    ambiguous["handled_correctly"] = ambiguous["guardrail_triggered"].notna() | ambiguous["answer"].apply(_asked_for_clarification)
    print(ambiguous[["id", "question", "answer", "handled_correctly"]].to_string(index=False))
    print(f"\nAmbiguous handled correctly: {ambiguous['handled_correctly'].sum()}/{len(ambiguous)}")

    print("\n=== Faithfulness / Answer Relevance / Context Relevance (answered questions only) ===")
    answered = df[df["guardrail_triggered"].isna()]
    print(answered[["faithfulness", "answer_relevance", "context_relevance"]].mean().to_string())

    print("\n=== Same, broken down by category ===")
    print(answered.groupby("category")[["faithfulness", "answer_relevance", "context_relevance"]].mean().to_string())


if __name__ == "__main__":
    main()
