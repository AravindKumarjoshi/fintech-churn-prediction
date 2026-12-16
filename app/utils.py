"""Cached data, model, and formatting utilities for the Streamlit dashboard."""

from __future__ import annotations

import json
from typing import Any

import joblib
import pandas as pd
import streamlit as st

from config.settings import (
    CLEANED_DATA_PATH,
    EDA_SUMMARY_PATH,
    EVALUATION_SUMMARY_PATH,
    MODEL_ARTIFACT_PATH,
    MODEL_METADATA_PATH,
    RISK_REPORT_PATH,
)
from src.data_cleaning import validate_and_flag_raw
from src.evaluation import assign_risk_category, recommend_retention_action


@st.cache_resource(max_entries=2)
def load_model_pipeline() -> Any:
    """Load the serialized end-to-end scikit-learn churn prediction pipeline."""
    return joblib.load(MODEL_ARTIFACT_PATH)


@st.cache_data(ttl=3600, max_entries=4)
def load_json_artifact(path_str: str) -> dict[str, Any]:
    """Read a JSON summary file from disk."""
    with open(path_str, encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data(ttl=3600, max_entries=2)
def load_cleaned_customers() -> pd.DataFrame:
    """Load the cleaned and feature-engineered 100k customer dataset."""
    return pd.read_csv(CLEANED_DATA_PATH)


@st.cache_data(ttl=3600, max_entries=2)
def load_risk_report() -> pd.DataFrame:
    """Load the customer-level out-of-sample risk prediction report."""
    return pd.read_csv(RISK_REPORT_PATH)


def get_model_metadata() -> dict[str, Any]:
    return load_json_artifact(str(MODEL_METADATA_PATH))


def get_eval_summary() -> dict[str, Any]:
    return load_json_artifact(str(EVALUATION_SUMMARY_PATH))


def get_eda_summary() -> dict[str, Any]:
    return load_json_artifact(str(EDA_SUMMARY_PATH))


def predict_single_customer(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate a single customer record and run end-to-end churn prediction."""
    pipeline = load_model_pipeline()
    meta = get_model_metadata()

    raw_row = pd.DataFrame([payload])
    validated_row, _ = validate_and_flag_raw(raw_row, drop_duplicates=False)
    drop_cols = [c for c in ("customer_id", "churn_90d") if c in validated_row.columns]
    X_row = validated_row.drop(columns=drop_cols)

    prob = float(pipeline.predict_proba(X_row)[0, 1])
    high_thresh = float(meta["high_risk_threshold"])
    med_thresh = float(meta["medium_risk_threshold"])

    risk_tier = assign_risk_category(prob, high_threshold=high_thresh, medium_threshold=med_thresh)
    predicted_churn = int(prob >= high_thresh)
    action = recommend_retention_action(payload, risk_tier)

    return {
        "churn_probability": round(prob, 4),
        "risk_category": risk_tier,
        "predicted_churn": predicted_churn,
        "decision_threshold": high_thresh,
        "recommended_action": action,
    }


def predict_batch_customers(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Validate and score an uploaded customer CSV batch."""
    pipeline = load_model_pipeline()
    meta = get_model_metadata()
    high_thresh = float(meta["high_risk_threshold"])
    med_thresh = float(meta["medium_risk_threshold"])

    validated, _ = validate_and_flag_raw(raw_df, drop_duplicates=False)
    drop_cols = [c for c in ("customer_id", "churn_90d") if c in validated.columns]
    X_batch = validated.drop(columns=drop_cols)

    probs = pipeline.predict_proba(X_batch)[:, 1]
    out = raw_df.copy()
    out["churn_probability"] = probs.round(4)
    out["predicted_churn"] = (probs >= high_thresh).astype(int)
    out["risk_category"] = [
        assign_risk_category(float(p), high_threshold=high_thresh, medium_threshold=med_thresh)
        for p in probs
    ]
    out["recommended_action"] = [
        recommend_retention_action(row, row["risk_category"])
        for row in out.to_dict(orient="records")
    ]
    return out
