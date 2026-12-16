"""End-to-end orchestrator CLI for the FinTech Churn Prediction pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from config.settings import CLEANED_DATA_PATH, RAW_DATA_PATH, TARGET_COL
from src.data_cleaning import (
    AdvancedDataCleaner,
    benchmark_imputation_methods,
    validate_and_flag_raw,
)
from src.db_mysql import sync_database
from src.eda_analysis import run_eda_and_save
from src.feature_engineering import add_domain_features
from src.modeling import train_and_evaluate_models


def run_full_pipeline(
    raw_path: Path = RAW_DATA_PATH,
    cleaned_path: Path = CLEANED_DATA_PATH,
    run_benchmark: bool = True,
    run_db_sync: bool = True,
) -> dict[str, object]:
    """Execute cleaning, imputation, EDA, modeling, threshold tuning, risk export, and DB sync."""
    print(f"[1/5] Loading raw dataset from {raw_path} ...")
    raw_df = pd.read_csv(raw_path)

    print("[2/5] Validating schema, handling sentinels, and fitting advanced imputation ...")
    validated_df, audit_report = validate_and_flag_raw(raw_df, drop_duplicates=True)
    cleaner = AdvancedDataCleaner()
    cleaner.fit(validated_df.drop(columns=[TARGET_COL]))
    cleaned_df = cleaner.transform(validated_df)
    cleaned_df = add_domain_features(cleaned_df)

    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(cleaned_path, index=False)

    imputation_benchmark = benchmark_imputation_methods(raw_df) if run_benchmark else {}

    print("[3/5] Running EDA, statistical tests, and generating visualizations ...")
    eda_summary = run_eda_and_save(
        raw_df=raw_df,
        cleaned_df=cleaned_df,
        audit_report=audit_report,
        imputation_benchmark=imputation_benchmark,
    )

    print("[4/5] Training & tuning ML models + optimizing validation threshold ...")
    model_summary = train_and_evaluate_models(raw_df)

    db_summary: dict[str, object] = {}
    if run_db_sync:
        print("[5/5] Loading cleaned data & predictions into database ...")
        db_summary = sync_database(cleaned_path=cleaned_path)
    else:
        print("[5/5] Skipping database sync (--skip-db specified).")

    return {
        "eda": eda_summary["dataset_overview"],
        "best_model": model_summary["best_model_name"],
        "selected_threshold": model_summary["selected_threshold"],
        "database": db_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run FinTech Savings Account Dormancy & Churn ML Pipeline"
    )
    parser.add_argument("--skip-benchmark", action="store_true", help="Skip imputation benchmark")
    parser.add_argument("--skip-db", action="store_true", help="Skip MySQL/SQLite load")
    args = parser.parse_args()

    summary = run_full_pipeline(
        run_benchmark=not args.skip_benchmark,
        run_db_sync=not args.skip_db,
    )
    print("\nPipeline complete:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
