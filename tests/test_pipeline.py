"""Automated unit, pipeline, and Streamlit AppTest verification suite."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from config.settings import (
    BASE_DIR,
    CLEANED_DATA_PATH,
    MODEL_ARTIFACT_PATH,
    RISK_REPORT_PATH,
)
from src.data_cleaning import AdvancedDataCleaner, validate_and_flag_raw
from src.evaluation import assign_risk_category, recommend_retention_action, sweep_thresholds
from src.feature_engineering import add_domain_features


def _sample_raw_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 60
    df = pd.DataFrame(
        {
            "customer_id": [f"FS{100000 + i}" for i in range(n)],
            "age": np.where(np.arange(n) == 0, 0, np.where(np.arange(n) == 1, 125, rng.integers(20, 65, n))),
            "region": rng.choice(["Metro", "Tier 1", "Tier 2", "Rural"], size=n),
            "employment_type": [None if i % 10 == 0 else "Salaried" for i in range(n)],
            "annual_income_inr": [np.nan if i % 12 == 0 else float(rng.integers(25000, 120000)) for i in range(n)],
            "account_tenure_months": rng.integers(1, 72, size=n),
            "app_plan": [None if i % 15 == 0 else rng.choice(["Basic", "Plus", "Premium"]) for i in range(n)],
            "risk_segment": rng.choice(["Low", "Medium", "High"], size=n),
            "monthly_transactions": rng.integers(0, 20, size=n),
            "monthly_spend_inr": [np.nan if i % 11 == 0 else float(rng.uniform(200, 2000)) for i in range(n)],
            "average_balance_inr": [np.nan if i % 9 == 0 else float(rng.uniform(2000, 25000)) for i in range(n)],
            "failed_payments_6m": [np.nan if i % 14 == 0 else float(rng.integers(0, 4)) for i in range(n)],
            "support_tickets_6m": rng.integers(0, 4, size=n),
            "days_since_last_login": [999.0 if i == 2 else (np.nan if i % 13 == 0 else float(rng.integers(0, 45))) for i in range(n)],
            "has_savings_goal": rng.integers(0, 2, size=n),
            "auto_save_enabled": rng.integers(0, 2, size=n),
            "churn_90d": [1 if i < 6 else 0 for i in range(n)],
        }
    )
    return df


def test_validate_and_flag_raw_handles_sentinels_and_duplicates():
    raw = _sample_raw_df()
    # Add exact duplicate row
    dup = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    cleaned, audit = validate_and_flag_raw(dup, drop_duplicates=True)

    assert len(cleaned) == len(raw)
    assert audit.exact_duplicates_removed == 1
    assert audit.invalid_age_count == 2  # age 0 and age 125
    assert audit.login_sentinel_count == 1  # 999.0
    assert cleaned["age"].isna().sum() == 2
    assert cleaned.loc[2, "login_sentinel_flag"] == 1
    assert pd.isna(cleaned.loc[2, "days_since_last_login"])


def test_advanced_data_cleaner_removes_all_nulls_and_is_leakage_free():
    raw = _sample_raw_df()
    validated, _ = validate_and_flag_raw(raw, drop_duplicates=True)
    train_x = validated.iloc[:45].drop(columns=["customer_id", "churn_90d"])
    test_x = validated.iloc[45:].drop(columns=["customer_id", "churn_90d"])

    cleaner = AdvancedDataCleaner(winsor_quantile=0.995, random_state=42)
    cleaner.fit(train_x)
    out_train = cleaner.transform(train_x)
    out_test = cleaner.transform(test_x)

    assert out_train.isna().sum().sum() == 0
    assert out_test.isna().sum().sum() == 0
    assert (out_train["age"] >= 18).all() and (out_train["age"] <= 85).all()
    assert (out_test["days_since_last_login"] <= 90).all()
    assert "Undisclosed" in out_train["employment_type"].values


def test_domain_feature_engineering_outputs_expected_columns():
    raw = _sample_raw_df()
    validated, _ = validate_and_flag_raw(raw, drop_duplicates=True)
    cleaner = AdvancedDataCleaner(random_state=42).fit(validated.drop(columns=["customer_id", "churn_90d"]))
    cleaned = cleaner.transform(validated)
    featured = add_domain_features(cleaned)

    for col in [
        "engagement_score",
        "friction_index",
        "has_any_friction",
        "dormancy_risk_ratio",
        "early_tenure_flag",
        "savings_commitment_score",
        "spend_per_transaction",
        "spend_to_income_ratio",
        "balance_to_income_ratio",
        "high_risk_and_friction",
    ]:
        assert col in featured.columns
        assert featured[col].isna().sum() == 0


def test_threshold_sweep_and_risk_categorization():
    y_true = np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 1])
    y_prob = np.array([0.05, 0.10, 0.15, 0.20, 0.65, 0.72, 0.30, 0.55, 0.08, 0.85])
    sweep_df, f1_best, biz_best = sweep_thresholds(y_true, y_prob)

    assert not sweep_df.empty
    assert 0.05 <= f1_best["threshold"] <= 0.90
    assert 0.05 <= biz_best["threshold"] <= 0.90
    assert assign_risk_category(0.80, 0.50, 0.25) == "High Risk"
    assert assign_risk_category(0.35, 0.50, 0.25) == "Medium Risk"
    assert assign_risk_category(0.10, 0.50, 0.25) == "Low Risk"

    action = recommend_retention_action({"failed_payments_6m": 3, "support_tickets_6m": 2}, "High Risk")
    assert "Concierge" in action


@pytest.mark.skipif(
    not (MODEL_ARTIFACT_PATH.exists() and CLEANED_DATA_PATH.exists() and RISK_REPORT_PATH.exists()),
    reason="Trained model & processed artifacts required for Streamlit AppTest.",
)
def test_streamlit_multipage_app_renders_without_errors():
    entry = str(BASE_DIR / "streamlit_app.py")
    at = AppTest.from_file(entry, default_timeout=20).run()
    assert not at.exception

    for page_rel in [
        "app_pages/predict.py",
        "app_pages/models.py",
        "app_pages/customers.py",
    ]:
        at.switch_page(page_rel).run(timeout=20)
        assert not at.exception, f"Exception on {page_rel}: {at.exception}"
