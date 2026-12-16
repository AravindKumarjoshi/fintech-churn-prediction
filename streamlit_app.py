"""FinTech Savings Account Dormancy & Churn Prediction — Streamlit Entrypoint."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.utils import get_model_metadata

st.set_page_config(
    page_title="FinTech Churn Intelligence",
    page_icon=":material/account_balance:",
    layout="wide",
)

meta = get_model_metadata()

pages = [
    st.Page(
        "app_pages/overview.py",
        title="Portfolio overview & EDA",
        icon=":material/analytics:",
        default=True,
        help=(
            "Explore portfolio churn KPIs, behavioral dormancy curves, and "
            "statistical significance findings across 100,000 savings accounts."
        ),
    ),
    st.Page(
        "app_pages/predict.py",
        title="Churn predictor & simulator",
        icon=":material/psychology:",
        help=(
            "Score an individual customer in real time, simulate retention levers, "
            "or upload a customer CSV batch for churn risk scoring."
        ),
    ),
    st.Page(
        "app_pages/models.py",
        title="Model evaluation & threshold ROI",
        icon=":material/tune:",
        help=(
            "Compare Logistic Regression, SMOTE, Random Forest, Extra Trees, and "
            "HistGradientBoosting models and tune business cost thresholds."
        ),
    ),
    st.Page(
        "app_pages/customers.py",
        title="High-risk action queue & SQL",
        icon=":material/group:",
        help=(
            "Inspect segmented high-risk customers from the SQL database, drill "
            "into retention playbooks, and export outreach lists."
        ),
    ),
]

page = st.navigation(pages, position="sidebar")

with st.sidebar:
    st.divider()
    st.caption(
        f"**Active model:** {meta.get('best_model_name', 'N/A')}  \n"
        f"**Operational threshold:** {meta.get('selected_threshold', 0.5):.2f}  \n"
        f"**Medium / High cutoffs:** {meta.get('medium_risk_threshold', 0.25):.2f} / "
        f"{meta.get('high_risk_threshold', 0.5):.2f}"
    )

st.title(page.title, icon=page.icon, anchor=False)
page.run()
