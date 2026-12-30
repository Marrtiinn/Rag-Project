"""Evaluates the pipeline on the dev or the held-out question set.

  dev      data/evaluation/eval_dataset.json, used to choose chunking, embeddings and top-k.
  heldout  data/evaluation/heldout_dataset.json, never use it to change a setting or prompt.

--retrieval-only needs no LLM. It reports recall, precision and how often the relevance
threshold alone abstains. Without it, every question is answered and judged by the LLM.

Finished questions are cached, so an interrupted run (e.g. by a daily quota) continues where
it stopped. The summary always states how many questions it covers.

Usage:
    python scripts/run_evaluation.py --dataset heldout --retrieval-only
    python scripts/run_evaluation.py --dataset heldout [--limit N] [--delay 13] [--no-cache]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.chunking.chunker import ChunkConfig, chunk_documents
from src.evaluation.abstention import CLARIFICATION_CATEGORY, UNANSWERABLE_CATEGORIES, abstention_metrics
from src.evaluation.error_analysis import asked_for_clarification
from src.evaluation.eval_utils import load_eval_dataset, retrieved_sources
from src.evaluation.generation_metrics import JUDGE_SYSTEM_PROMPT, SCORES, judge_answer
from src.evaluation.retrieval_metrics import precision_at_k, recall_at_k
from src.generation.llm_client import get_llm
from src.generation.llm_utils import QuotaExhaustedError
from src.generation.prompts import SYSTEM_PROMPT
from src.generation.rag_pipeline import answer_question
from src.ingestion.loader import load_knowledge_base
from src.retrieval.retriever import similarity_topk
from src.retrieval.vector_store import build_index
from src.utils.config import Config, EVALUATION_DATA_DIR, RAW_DATA_DIR
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

PRODUCTION_CHUNK_CONFIG = ChunkConfig(strategy="recursive", chunk_size=300, chunk_overlap=45)
DATASETS = {"dev": "eval_dataset.json", "heldout": "heldout_dataset.json"}
RESULTS_DIR = EVALUATION_DATA_DIR / "results"


def mean(values) -> float | None:
    values = [v for v in values if v is not None and v == v]
    return round(sum(values) / len(values), 4) if values else None


def base_row(question: dict, chunks: list) -> dict:
    sources, expected = retrieved_sources(chunks), question["expected_sources"]
    return {
        **question,
        "retrieved_sources": sources,
        "top_score": round(chunks[0].score, 4) if chunks else None,
        "recall": recall_at_k(sources, expected) if expected else None,
        "precision": precision_at_k(sources, expected) if expected else None,
    }


def evaluate_retrieval(dataset: list[dict], store, config: Config) -> list[dict]:
    rows = []
    for question in dataset:
        row = base_row(question, similarity_topk(store, question["question"], k=config.retrieval_top_k))
        row["abstained"] = row["top_score"] is None or row["top_score"] < config.retrieval_score_threshold
        rows.append(row)
    return rows


def evaluate_question(question: dict, store, llm, config: Config, delay: float) -> dict:
    result = answer_question(
        question["question"], store, llm,
        top_k=config.retrieval_top_k, score_threshold=config.retrieval_score_threshold,
    )
    if result.guardrail_triggered != "low_relevance":
        time.sleep(delay)
    cited = [c.source for c in result.citations]
    row = {
        **base_row(question, result.retrieved_chunks),
        "answer": result.answer,
        "guardrail_triggered": result.guardrail_triggered,
        "citation_sources": cited,
        "abstained": result.guardrail_triggered is not None,
        **dict.fromkeys(SCORES),
        "rationale": "",
    }
    if result.guardrail_triggered is None:
        judged = judge_answer(
            llm, question["question"], result.retrieved_chunks, result.answer, question["expected_answer"]
        )
        time.sleep(delay)
        # The LLM may decline in its own words instead of returning the sentinel.
        row["abstained"] = judged.pop("declined")
        row.update(judged)
        if question["expected_sources"] and not row["abstained"]:
            row["citation_recall"] = recall_at_k(cited, question["expected_sources"])
            row["citation_precision"] = precision_at_k(cited, question["expected_sources"])
    return row


def evaluate_generation(
    dataset: list[dict], store, llm, config: Config, delay: float, cache_path: Path, use_cache: bool
) -> list[dict]:
    settings = json.dumps([
        config.llm_provider, config.llm_model, config.embedding_model, config.retrieval_top_k,
        config.retrieval_score_threshold, SYSTEM_PROMPT, JUDGE_SYSTEM_PROMPT,
        [[p.name, p.read_text(encoding="utf-8")] for p in sorted(RAW_DATA_DIR.rglob("*.md"))],
    ])
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if use_cache and cache_path.exists() else {}
    rows = []
    for i, question in enumerate(dataset, start=1):
        # Any change to the settings, prompts, documents or question gives a new key.
        key = hashlib.sha256((settings + json.dumps(question, sort_keys=True)).encode()).hexdigest()
        if key not in cache:
            logger.info("[%d/%d] %s: %s", i, len(dataset), question["id"], question["question"])
            try:
                cache[key] = evaluate_question(question, store, llm, config, delay)
            except QuotaExhaustedError as exc:
                logger.error("Stopped at %s: %s", question["id"], exc)
                break
            cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
        rows.append(cache[key])
    return rows


def summarize(rows: list[dict], total: int, config: Config, retrieval_only: bool) -> dict:
    answerable = [r for r in rows if r["category"] not in UNANSWERABLE_CATEGORIES | {CLARIFICATION_CATEGORY}]
    summary = {
        "completed": f"{len(rows)}/{total}",
        "top_k": config.retrieval_top_k,
        "score_threshold": config.retrieval_score_threshold,
        "embedding_model": config.embedding_model,
        "recall_at_k": mean(r["recall"] for r in rows),
        "precision_at_k": mean(r["precision"] for r in rows),
        "abstention": abstention_metrics(rows),
        "declined_by_category": {
            category: f"{sum(r['abstained'] for r in rows if r['category'] == category)}"
            f"/{sum(r['category'] == category for r in rows)}"
            for category in sorted({r["category"] for r in rows})
        },
    }
    if retrieval_only:
        return {"stage": "relevance threshold only, no LLM", **summary}
    answered = [r for r in answerable if not r["abstained"]]
    ambiguous = [r for r in rows if r["category"] == CLARIFICATION_CATEGORY]
    return {
        "stage": "full pipeline",
        "llm": f"{config.llm_provider}/{config.llm_model}",
        **summary,
        "answered_answerable_questions": len(answered),
        **{name: mean(r[name] for r in answered) for name in SCORES},
        "citation_recall": mean(r.get("citation_recall") for r in answered),
        "citation_precision": mean(r.get("citation_precision") for r in answered),
        "answers_without_citation": sum(not r["citation_sources"] for r in answered),
        "judge_failures": sum(r["guardrail_triggered"] is None and r["faithfulness"] is None for r in rows),
        "ambiguous_clarified_or_declined":
            f"{sum(r['abstained'] or asked_for_clarification(r['answer']) for r in ambiguous)}/{len(ambiguous)}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--delay", type=float, default=13.0,
                        help="seconds between LLM calls (default suits a limit of 5 requests/minute)")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    config = Config.load()
    llm = None if args.retrieval_only else get_llm(config)
    dataset = load_eval_dataset(EVALUATION_DATA_DIR / DATASETS[args.dataset])
    total = len(dataset)
    dataset = dataset[: args.limit]
    # Built fresh so that a stale persisted index cannot affect the results.
    store = build_index(chunk_documents(load_knowledge_base(RAW_DATA_DIR), PRODUCTION_CHUNK_CONFIG), config.embedding_model)

    if args.retrieval_only:
        rows = evaluate_retrieval(dataset, store, config)
    else:
        rows = evaluate_generation(
            dataset, store, llm, config, args.delay,
            EVALUATION_DATA_DIR / f"{args.dataset}_generation_cache.json", not args.no_cache,
        )
    if not rows:
        raise SystemExit("No question was completed.")

    summary = summarize(rows, total, config, args.retrieval_only)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{args.dataset}_{'retrieval' if args.retrieval_only else 'generation'}"
    pd.DataFrame(rows).to_csv(RESULTS_DIR / f"{stem}.csv", index=False)
    (RESULTS_DIR / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
