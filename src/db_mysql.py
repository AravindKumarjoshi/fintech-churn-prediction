"""MySQL database loader & analytical query runner (with local SQLite fallback).

Creates and populates two relational tables matching ``sql/schema.sql``:
- ``customers_cleaned`` (100,000 cleaned + feature-engineered customer records)
- ``customer_churn_predictions`` (100,000 out-of-sample risk predictions & actions)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from config.settings import (
    CLEANED_DATA_PATH,
    DB_BACKEND,
    MYSQL_DATABASE,
    MYSQL_HOST,
    MYSQL_PASSWORD,
    MYSQL_PORT,
    MYSQL_USER,
    RISK_REPORT_PATH,
    SQLITE_PATH,
)

logger = logging.getLogger(__name__)

CUSTOMERS_DB_COLS = [
    "customer_id",
    "age",
    "region",
    "employment_type",
    "annual_income_inr",
    "account_tenure_months",
    "app_plan",
    "risk_segment",
    "monthly_transactions",
    "monthly_spend_inr",
    "average_balance_inr",
    "failed_payments_6m",
    "support_tickets_6m",
    "days_since_last_login",
    "has_savings_goal",
    "auto_save_enabled",
    "churn_90d",
    "age_invalid_flag",
    "login_sentinel_flag",
    "employment_missing_flag",
    "app_plan_missing_flag",
    "spend_without_txn_flag",
    "engagement_score",
    "friction_index",
    "balance_to_income_ratio",
    "spend_to_income_ratio",
    "spend_per_transaction",
    "savings_commitment_score",
]

PREDICTIONS_DB_COLS = [
    "customer_id",
    "churn_probability",
    "predicted_churn",
    "risk_category",
    "actual_churn_90d",
    "recommended_action",
    "model_name",
    "decision_threshold",
]


def get_mysql_engine(include_db: bool = True) -> Engine:
    """Create SQLAlchemy engine for MySQL using PyMySQL."""
    db_part = f"/{MYSQL_DATABASE}" if include_db else ""
    url = (
        f"mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}"
        f"@{MYSQL_HOST}:{MYSQL_PORT}{db_part}?charset=utf8mb4"
    )
    return create_engine(url, pool_pre_ping=True)


def get_sqlite_engine(sqlite_path: Path = SQLITE_PATH) -> Engine:
    """Create SQLAlchemy engine for local SQLite analytical mirror."""
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(f"sqlite:///{sqlite_path}")


def _ensure_mysql_database() -> None:
    server_engine = get_mysql_engine(include_db=False)
    with server_engine.begin() as conn:
        conn.execute(text(f"CREATE DATABASE IF NOT EXISTS `{MYSQL_DATABASE}`"))
    server_engine.dispose()


def _create_tables(engine: Engine, is_mysql: bool) -> None:
    pk_type = "VARCHAR(16)" if is_mysql else "TEXT"
    str32 = "VARCHAR(32)" if is_mysql else "TEXT"
    str16 = "VARCHAR(16)" if is_mysql else "TEXT"
    str64 = "VARCHAR(64)" if is_mysql else "TEXT"
    str128 = "VARCHAR(128)" if is_mysql else "TEXT"
    dbl = "DOUBLE" if is_mysql else "REAL"

    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS customer_churn_predictions"))
        conn.execute(text("DROP TABLE IF EXISTS customers_cleaned"))

        conn.execute(
            text(
                f"""
                CREATE TABLE customers_cleaned (
                    customer_id {pk_type} NOT NULL PRIMARY KEY,
                    age INTEGER NOT NULL,
                    region {str32} NOT NULL,
                    employment_type {str32} NOT NULL,
                    annual_income_inr {dbl} NOT NULL,
                    account_tenure_months INTEGER NOT NULL,
                    app_plan {str32} NOT NULL,
                    risk_segment {str16} NOT NULL,
                    monthly_transactions INTEGER NOT NULL,
                    monthly_spend_inr {dbl} NOT NULL,
                    average_balance_inr {dbl} NOT NULL,
                    failed_payments_6m INTEGER NOT NULL,
                    support_tickets_6m INTEGER NOT NULL,
                    days_since_last_login INTEGER NOT NULL,
                    has_savings_goal INTEGER NOT NULL,
                    auto_save_enabled INTEGER NOT NULL,
                    churn_90d INTEGER NOT NULL,
                    age_invalid_flag INTEGER NOT NULL,
                    login_sentinel_flag INTEGER NOT NULL,
                    employment_missing_flag INTEGER NOT NULL,
                    app_plan_missing_flag INTEGER NOT NULL,
                    spend_without_txn_flag INTEGER NOT NULL,
                    engagement_score {dbl} NOT NULL,
                    friction_index {dbl} NOT NULL,
                    balance_to_income_ratio {dbl} NOT NULL,
                    spend_to_income_ratio {dbl} NOT NULL,
                    spend_per_transaction {dbl} NOT NULL,
                    savings_commitment_score INTEGER NOT NULL
                )
                """
            )
        )

        conn.execute(
            text(
                f"""
                CREATE TABLE customer_churn_predictions (
                    customer_id {pk_type} NOT NULL PRIMARY KEY,
                    churn_probability {dbl} NOT NULL,
                    predicted_churn INTEGER NOT NULL,
                    risk_category {str16} NOT NULL,
                    actual_churn_90d INTEGER NOT NULL,
                    recommended_action {str128} NOT NULL,
                    model_name {str64} NOT NULL,
                    decision_threshold {dbl} NOT NULL,
                    FOREIGN KEY (customer_id) REFERENCES customers_cleaned (customer_id)
                )
                """
            )
        )

        # Indexes for fast analytical filtering
        conn.execute(text("CREATE INDEX idx_cust_churn ON customers_cleaned (churn_90d)"))
        conn.execute(text("CREATE INDEX idx_cust_risk ON customers_cleaned (risk_segment)"))
        conn.execute(text("CREATE INDEX idx_pred_cat ON customer_churn_predictions (risk_category)"))


def load_dataframes_to_engine(
    engine: Engine,
    cleaned_df: pd.DataFrame,
    risk_df: pd.DataFrame,
    is_mysql: bool = True,
) -> dict[str, Any]:
    """Create schema and bulk-insert cleaned customers & predictions."""
    _create_tables(engine, is_mysql=is_mysql)

    cust_payload = cleaned_df[CUSTOMERS_DB_COLS].copy()
    pred_payload = risk_df[PREDICTIONS_DB_COLS].copy()

    insert_method = "multi" if is_mysql else None
    batch_size = 1500 if is_mysql else 5000

    cust_payload.to_sql(
        "customers_cleaned",
        con=engine,
        if_exists="append",
        index=False,
        chunksize=batch_size,
        method=insert_method,
    )
    pred_payload.to_sql(
        "customer_churn_predictions",
        con=engine,
        if_exists="append",
        index=False,
        chunksize=batch_size,
        method=insert_method,
    )

    with engine.connect() as conn:
        cust_count = int(conn.execute(text("SELECT COUNT(*) FROM customers_cleaned")).scalar() or 0)
        pred_count = int(conn.execute(text("SELECT COUNT(*) FROM customer_churn_predictions")).scalar() or 0)
        risk_summary = pd.read_sql(
            text(
                """
                SELECT
                    risk_category,
                    COUNT(*) AS customer_count,
                    ROUND(AVG(churn_probability) * 100, 2) AS avg_pred_prob_pct,
                    ROUND(AVG(actual_churn_90d) * 100, 2) AS actual_churn_pct
                FROM customer_churn_predictions
                GROUP BY risk_category
                ORDER BY actual_churn_pct DESC
                """
            ),
            con=conn,
        )

    return {
        "customers_cleaned_rows": cust_count,
        "customer_churn_predictions_rows": pred_count,
        "risk_tier_sql_verification": risk_summary.to_dict(orient="records"),
    }


def sync_database(
    cleaned_path: Path = CLEANED_DATA_PATH,
    risk_report_path: Path = RISK_REPORT_PATH,
) -> dict[str, Any]:
    """Load cleaned & scored datasets into MySQL (falling back cleanly to SQLite if offline)."""
    cleaned_df = pd.read_csv(cleaned_path)
    risk_df = pd.read_csv(risk_report_path)

    mysql_status: dict[str, Any] = {"attempted": DB_BACKEND == "mysql", "connected": False}
    if DB_BACKEND == "mysql":
        try:
            _ensure_mysql_database()
            mysql_engine = get_mysql_engine(include_db=True)
            stats = load_dataframes_to_engine(mysql_engine, cleaned_df, risk_df, is_mysql=True)
            mysql_engine.dispose()
            mysql_status.update({"connected": True, "database": MYSQL_DATABASE, **stats})
            return {"backend": "mysql", "mysql": mysql_status}
        except SQLAlchemyError as exc:
            mysql_status["error"] = str(exc)
            logger.warning("MySQL unavailable (%s); mirroring schema to SQLite at %s", exc, SQLITE_PATH)

    sqlite_engine = get_sqlite_engine(SQLITE_PATH)
    sqlite_stats = load_dataframes_to_engine(sqlite_engine, cleaned_df, risk_df, is_mysql=False)
    sqlite_engine.dispose()
    return {
        "backend": "sqlite_fallback",
        "sqlite_path": str(SQLITE_PATH),
        "mysql": mysql_status,
        **sqlite_stats,
    }


def query_sql_analytics(sql_query: str, params: dict[str, Any] | None = None) -> pd.DataFrame:
    """Execute a parameterized read-only SQL query against MySQL or SQLite fallback."""
    bind_params = params or {}
    if DB_BACKEND == "mysql":
        try:
            eng = get_mysql_engine(include_db=True)
            df = pd.read_sql(text(sql_query), con=eng, params=bind_params)
            eng.dispose()
            return df
        except SQLAlchemyError:
            pass
    eng = get_sqlite_engine(SQLITE_PATH)
    df = pd.read_sql(text(sql_query), con=eng, params=bind_params)
    eng.dispose()
    return df


if __name__ == "__main__":
    import json

    result = sync_database()
    print(json.dumps(result, indent=2))
