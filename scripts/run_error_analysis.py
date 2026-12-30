"""Lists likely failures in the results of a full scripts/run_evaluation.py run.

Usage:
    python scripts/run_error_analysis.py --dataset heldout
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.evaluation.error_analysis import classify_row, root_cause_and_fix
from src.utils.config import EVALUATION_DATA_DIR
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["dev", "heldout"], required=True)
    dataset = parser.parse_args().dataset
    results_dir = EVALUATION_DATA_DIR / "results"
    results_path = results_dir / f"{dataset}_generation.csv"
    if not results_path.exists():
        raise SystemExit(
            f"{results_path} not found -- run scripts/run_evaluation.py first."
        )

    df = pd.read_csv(results_path)
    rows = []
    for _, row in df.iterrows():
        failures = classify_row(row.to_dict())
        for failure in failures:
            root_cause, fix = root_cause_and_fix(failure)
            rows.append({
                "id": row["id"],
                "question": row["question"],
                "expected_source": row["expected_sources"],
                "retrieved_source": row["retrieved_sources"],
                "failure_type": failure,
                "root_cause": root_cause,
                "potential_fix": fix,
            })

    analysis_df = pd.DataFrame(rows)
    analysis_df.to_csv(results_dir / f"{dataset}_error_analysis.csv", index=False)

    print(f"Total rows evaluated: {len(df)}")
    print(f"Total flagged issues: {len(analysis_df)}")
    if not analysis_df.empty:
        print("\nFailure type counts:")
        print(analysis_df["failure_type"].str.extract(r"^([^(]+)")[0].str.strip().value_counts().to_string())
        print("\nFull table:")
        print(analysis_df.to_string(index=False))
    else:
        print("No issues flagged by the automated classifier.")


if __name__ == "__main__":
    main()
