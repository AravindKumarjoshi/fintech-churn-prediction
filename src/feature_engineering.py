"""Domain feature engineering and scikit-learn preprocessing pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config.settings import BINARY_COLS, CATEGORICAL_COLS

MODEL_NUMERIC_FEATURES = [
    "age",
    "annual_income_inr",
    "account_tenure_months",
    "monthly_transactions",
    "monthly_spend_inr",
    "average_balance_inr",
    "failed_payments_6m",
    "support_tickets_6m",
    "days_since_last_login",
    # Missingness & data quality flags
    "employment_missing_flag",
    "app_plan_missing_flag",
    "income_missing_flag",
    "balance_missing_flag",
    "spend_missing_flag",
    "failed_payments_missing_flag",
    "login_missing_flag",
    "total_missing_cols",
    "age_invalid_flag",
    "login_sentinel_flag",
    "spend_without_txn_flag",
    # Engineered behavioral & FinTech ratios
    "engagement_score",
    "friction_index",
    "has_any_friction",
    "dormancy_risk_ratio",
    "early_tenure_flag",
    "savings_commitment_score",
    "spend_per_transaction",
    "spend_to_income_ratio",
    "balance_to_income_ratio",
    "log_annual_income",
    "log_monthly_spend",
    "log_average_balance",
    "log_days_since_last_login",
    "high_risk_and_friction",
]

MODEL_CATEGORICAL_FEATURES = list(CATEGORICAL_COLS)
MODEL_BINARY_FEATURES = list(BINARY_COLS)


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create FinTech behavioral, friction, engagement, and log features.

    Stateless row-wise transformation so it works identically on training,
    validation, test, batch scoring, and single-customer Streamlit inference.
    """
    out = df.copy()

    # Ensure missingness/anomaly flags exist even for single-row inference inputs
    default_zero_flags = [
        "employment_missing_flag",
        "app_plan_missing_flag",
        "income_missing_flag",
        "balance_missing_flag",
        "spend_missing_flag",
        "failed_payments_missing_flag",
        "login_missing_flag",
        "total_missing_cols",
        "age_invalid_flag",
        "login_sentinel_flag",
        "spend_without_txn_flag",
    ]
    for flag in default_zero_flags:
        if flag not in out.columns:
            out[flag] = 0

    monthly_income = out["annual_income_inr"] / 12.0

    out["engagement_score"] = (
        out["monthly_transactions"] / (out["days_since_last_login"] + 1.0)
    ).round(4)

    out["friction_index"] = (
        out["failed_payments_6m"] * 2.0 + out["support_tickets_6m"]
    ).round(2)

    out["has_any_friction"] = (
        (out["failed_payments_6m"] > 0) | (out["support_tickets_6m"] > 0)
    ).astype(int)

    out["dormancy_risk_ratio"] = (
        out["days_since_last_login"] / (out["account_tenure_months"] + 1.0)
    ).round(4)

    out["early_tenure_flag"] = (out["account_tenure_months"] <= 6).astype(int)

    out["savings_commitment_score"] = (
        out["has_savings_goal"].astype(int) + out["auto_save_enabled"].astype(int)
    )

    out["spend_per_transaction"] = (
        out["monthly_spend_inr"] / (out["monthly_transactions"] + 1.0)
    ).round(2)

    out["spend_to_income_ratio"] = (
        out["monthly_spend_inr"] / (monthly_income + 1.0)
    ).round(4)

    out["balance_to_income_ratio"] = (
        out["average_balance_inr"] / (out["annual_income_inr"] + 1.0)
    ).round(4)

    out["log_annual_income"] = np.log1p(np.clip(out["annual_income_inr"], 0.0, None)).round(4)
    out["log_monthly_spend"] = np.log1p(np.clip(out["monthly_spend_inr"], 0.0, None)).round(4)
    out["log_average_balance"] = np.log1p(np.clip(out["average_balance_inr"], 0.0, None)).round(4)
    out["log_days_since_last_login"] = np.log1p(
        np.clip(out["days_since_last_login"], 0.0, None)
    ).round(4)

    out["high_risk_and_friction"] = (
        (out["risk_segment"].astype(str) == "High") & (out["failed_payments_6m"] >= 1)
    ).astype(int)

    return out


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """Sklearn transformer wrapper for deterministic domain feature generation."""

    def fit(self, X: pd.DataFrame, y: object = None) -> "DomainFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        featured = add_domain_features(X)
        expected = MODEL_NUMERIC_FEATURES + MODEL_BINARY_FEATURES + MODEL_CATEGORICAL_FEATURES
        return featured[expected]


def build_feature_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Create ColumnTransformer with OneHotEncoding + optional StandardScaler."""
    num_transformer: object = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, MODEL_NUMERIC_FEATURES + MODEL_BINARY_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                MODEL_CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
