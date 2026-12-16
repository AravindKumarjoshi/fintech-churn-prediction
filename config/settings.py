"""Centralized paths, environment settings, and domain parameters."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "fintech_savings_dormancy.csv"
PROCESSED_DIR = DATA_DIR / "processed"
CLEANED_DATA_PATH = PROCESSED_DIR / "cleaned_customers.csv"
RISK_REPORT_PATH = PROCESSED_DIR / "customer_churn_risk_report.csv"

MODELS_DIR = BASE_DIR / "models"
MODEL_ARTIFACT_PATH = MODELS_DIR / "churn_model_pipeline.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
EVALUATION_SUMMARY_PATH = MODELS_DIR / "evaluation_summary.json"

REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
EDA_SUMMARY_PATH = REPORTS_DIR / "eda_statistical_summary.json"
WORD_REPORT_PATH = REPORTS_DIR / "FinTech_Churn_Project_Report.docx"
PPT_DECK_PATH = REPORTS_DIR / "FinTech_Churn_Presentation.pptx"

SQL_DIR = BASE_DIR / "sql"

# Reproducibility & Split Ratios
RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE_WITHIN_TRAIN = 0.20  # 64% train, 16% val, 20% test overall

# Domain Validation Bounds
VALID_AGE_MIN = 18
VALID_AGE_MAX = 85
MAX_VALID_LOGIN_DAYS = 90

# Raw Schema Columns
ID_COL = "customer_id"
TARGET_COL = "churn_90d"

CATEGORICAL_COLS = [
    "region",
    "employment_type",
    "app_plan",
    "risk_segment",
]

BINARY_COLS = [
    "has_savings_goal",
    "auto_save_enabled",
]

NUMERIC_COLS = [
    "age",
    "annual_income_inr",
    "account_tenure_months",
    "monthly_transactions",
    "monthly_spend_inr",
    "average_balance_inr",
    "failed_payments_6m",
    "support_tickets_6m",
    "days_since_last_login",
]

# Business Cost-Benefit Parameters (INR)
RETENTION_OFFER_COST_INR = float(os.getenv("RETENTION_OFFER_COST_INR", "150"))
CHURN_LOSS_VALUE_INR = float(os.getenv("CHURN_LOSS_VALUE_INR", "2500"))
RETENTION_SAVE_RATE = float(os.getenv("RETENTION_SAVE_RATE", "0.35"))

# Database Configuration
DB_BACKEND = os.getenv("DB_BACKEND", "mysql").lower()
MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))
MYSQL_USER = os.getenv("MYSQL_USER", "root")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "fintech_churn_db")
SQLITE_PATH = Path(os.getenv("SQLITE_PATH", str(PROCESSED_DIR / "fintech_churn.db")))
if not SQLITE_PATH.is_absolute():
    SQLITE_PATH = BASE_DIR / SQLITE_PATH
