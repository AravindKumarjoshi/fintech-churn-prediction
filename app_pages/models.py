"""Model comparison, threshold ROI simulator, and feature importance page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.utils import get_eval_summary
from config.settings import (
    CHURN_LOSS_VALUE_INR,
    FIGURES_DIR,
    RETENTION_OFFER_COST_INR,
    RETENTION_SAVE_RATE,
)

eval_data = get_eval_summary()
best_name = eval_data["best_model_name"]
test_comp = eval_data["test_comparison"]
val_comp = eval_data["validation_comparison"]

# Model Comparison Leaderboard (Held-out 20% Test Set)
with st.container(border=True):
    st.subheader("Held-out test set model benchmark (20,000 customers)", anchor=False)
    view_mode = st.segmented_control(
        "Evaluation threshold view",
        ["Validation-optimized threshold", "Default 0.50 threshold"],
        default="Validation-optimized threshold",
        required=True,
        label_visibility="collapsed",
    )

    metric_key = (
        "metrics_at_val_business_threshold"
        if view_mode == "Validation-optimized threshold"
        else "metrics_at_0_50"
    )
    rows = []
    for mname, mdata in test_comp.items():
        m = mdata[metric_key]
        rows.append(
            {
                "Model": f"{mname} (Selected)" if mname == best_name else mname,
                "Threshold": m["threshold"],
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1-Score": m["f1_score"],
                "ROC-AUC": m["roc_auc"],
                "PR-AUC": m["pr_auc"],
                "Targeted %": m["predicted_positive_rate_pct"],
            }
        )
    bench_df = pd.DataFrame(rows).sort_values("PR-AUC", ascending=False)
    st.dataframe(
        bench_df,
        hide_index=True,
        column_config={
            "Threshold": st.column_config.NumberColumn(format="%.2f"),
            "Accuracy": st.column_config.NumberColumn(format="%.4f"),
            "Precision": st.column_config.NumberColumn(format="%.4f"),
            "Recall": st.column_config.NumberColumn(format="%.4f"),
            "F1-Score": st.column_config.NumberColumn(format="%.4f"),
            "ROC-AUC": st.column_config.NumberColumn(format="%.4f"),
            "PR-AUC": st.column_config.ProgressColumn("PR-AUC", min_value=0.0, max_value=1.0, format="%.4f"),
            "Targeted %": st.column_config.NumberColumn("Flagged %", format="%.2f%%"),
        },
        alt="Model performance comparison across Accuracy, Precision, Recall, F1, ROC-AUC, and PR-AUC",
    )

# Interactive Threshold & Cost-Benefit Simulator
with st.container(border=True):
    st.subheader(f"Interactive threshold & retention ROI simulator ({best_name})", anchor=False)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        sim_thresh = st.slider(
            "Decision threshold",
            min_value=0.05,
            max_value=0.90,
            value=float(eval_data["selected_threshold"]),
            step=0.01,
        )
    with c2:
        offer_cost = st.number_input(
            "Offer cost / customer (INR)", min_value=10.0, max_value=2000.0, value=float(RETENTION_OFFER_COST_INR), step=25.0
        )
    with c3:
        churn_loss = st.number_input(
            "Churn loss value (INR)", min_value=500.0, max_value=25000.0, value=float(CHURN_LOSS_VALUE_INR), step=250.0
        )
    with c4:
        save_rate = st.slider(
            "Retention save rate", min_value=0.05, max_value=0.80, value=float(RETENTION_SAVE_RATE), step=0.05
        )

    sweep_df = pd.DataFrame(eval_data["validation_threshold_sweep"])
    sweep_df["sim_campaign_cost"] = sweep_df["targeted_count"] * offer_cost
    sweep_df["sim_gross_saved"] = sweep_df["tp"] * save_rate * churn_loss
    sweep_df["sim_net_benefit"] = sweep_df["sim_gross_saved"] - sweep_df["sim_campaign_cost"]

    closest_idx = (sweep_df["threshold"] - sim_thresh).abs().idxmin()
    sel_row = sweep_df.loc[closest_idx]

    with st.grid(4, row_height=115):
        st.metric("Precision", f"{sel_row['precision']*100:.2f}%", border=True, height="stretch")
        st.metric("Recall", f"{sel_row['recall']*100:.2f}%", border=True, height="stretch")
        st.metric("F1-Score", f"{sel_row['f1_score']:.4f}", border=True, height="stretch")
        st.metric(
            "Validation net benefit",
            f"Rs {sel_row['sim_net_benefit']:,.0f}",
            f"Targets {sel_row['targeted_pct']:.1f}% of base",
            delta_color="normal" if sel_row["sim_net_benefit"] >= 0 else "inverse",
            border=True,
            height="stretch",
        )

    chart_df = sweep_df[["threshold", "precision", "recall", "f1_score"]].copy()
    chart_df["threshold_lbl"] = chart_df["threshold"].map(lambda x: f"{x:.2f}")
    st.echarts_chart(
        {
            "legend": {},
            "tooltip": {"trigger": "axis"},
            "dataset": {"source": chart_df},
            "xAxis": {"type": "category", "name": "Threshold"},
            "yAxis": {"min": 0, "max": 1},
            "series": [
                {"type": "line", "name": "Precision", "showSymbol": False, "encode": {"x": "threshold_lbl", "y": "precision"}},
                {"type": "line", "name": "Recall", "showSymbol": False, "encode": {"x": "threshold_lbl", "y": "recall"}},
                {"type": "line", "name": "F1-Score", "showSymbol": False, "encode": {"x": "threshold_lbl", "y": "f1_score"}},
            ],
        },
        height=300,
        alt="Validation Precision, Recall, and F1 curves across decision thresholds",
    )

# Feature Importance & Static Evaluation Curves
col_fi, col_roc = st.columns(2)
with col_fi:
    with st.container(border=True):
        st.markdown(f"**Top 15 churn predictors ({best_name})**")
        fi_df = pd.DataFrame(eval_data["top_features"]).iloc[::-1].reset_index(drop=True)
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "grid": {"left": "35%", "right": "8%", "top": "6%", "bottom": "10%"},
                "dataset": {"source": fi_df},
                "xAxis": {"type": "value"},
                "yAxis": {"type": "category"},
                "series": [{"type": "bar", "name": "Importance", "encode": {"x": "importance", "y": "feature"}}],
            },
            height=420,
            alt="Top 15 model feature importances led by friction, failed payments, tenure, and risk segment",
        )

with col_roc:
    with st.container(border=True):
        st.markdown("**ROC-AUC & PR-AUC comparison (held-out test)**")
        roc_img = FIGURES_DIR / "06_model_comparison_roc_pr.png"
        cm_img = FIGURES_DIR / "08_confusion_matrix_and_risk_tiers.png"
        if roc_img.exists():
            st.image(str(roc_img), alt="ROC curve and Precision-Recall curve comparison on held-out test set")
        if cm_img.exists():
            st.image(str(cm_img), alt="Final confusion matrix and observed churn capture by customer risk tier")
