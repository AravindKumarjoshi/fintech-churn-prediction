"""Model evaluation metrics, validation threshold optimization, risk tiering, and plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from config.settings import (
    CHURN_LOSS_VALUE_INR,
    FIGURES_DIR,
    RETENTION_OFFER_COST_INR,
    RETENTION_SAVE_RATE,
)


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, and Confusion Matrix."""
    y_arr = np.asarray(y_true, dtype=int)
    prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (prob_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_arr, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_arr, y_pred)), 4),
        "precision": round(float(precision_score(y_arr, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_arr, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_arr, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_arr, prob_arr)), 4),
        "pr_auc": round(float(average_precision_score(y_arr, prob_arr)), 4),
        "predicted_positive_rate_pct": round(float(y_pred.mean() * 100.0), 2),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def sweep_thresholds(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    offer_cost_inr: float = RETENTION_OFFER_COST_INR,
    churn_loss_inr: float = CHURN_LOSS_VALUE_INR,
    save_rate: float = RETENTION_SAVE_RATE,
    thresholds: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Sweep probability thresholds on validation predictions to optimize F1 and Business Net Value."""
    y_arr = np.asarray(y_true, dtype=int)
    prob_arr = np.asarray(y_prob, dtype=float)
    grid = thresholds if thresholds is not None else np.round(np.arange(0.05, 0.91, 0.01), 2)

    rows = []
    for t in grid:
        y_pred = (prob_arr >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_arr, y_pred, labels=[0, 1]).ravel()
        targeted = tp + fp
        campaign_cost = targeted * offer_cost_inr
        gross_saved = tp * save_rate * churn_loss_inr
        net_value = gross_saved - campaign_cost
        roi_pct = ((gross_saved - campaign_cost) / campaign_cost * 100.0) if campaign_cost > 0 else 0.0

        rows.append(
            {
                "threshold": float(t),
                "precision": float(precision_score(y_arr, y_pred, zero_division=0)),
                "recall": float(recall_score(y_arr, y_pred, zero_division=0)),
                "f1_score": float(f1_score(y_arr, y_pred, zero_division=0)),
                "targeted_count": int(targeted),
                "targeted_pct": float(y_pred.mean() * 100.0),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
                "campaign_cost_inr": round(float(campaign_cost), 2),
                "gross_value_saved_inr": round(float(gross_saved), 2),
                "net_business_value_inr": round(float(net_value), 2),
                "roi_pct": round(float(roi_pct), 2),
            }
        )

    sweep_df = pd.DataFrame(rows)
    f1_best = sweep_df.sort_values(["f1_score", "precision"], ascending=False).iloc[0].to_dict()
    biz_best = sweep_df.sort_values(["net_business_value_inr", "f1_score"], ascending=False).iloc[0].to_dict()
    return sweep_df, f1_best, biz_best


def assign_risk_category(
    prob: float,
    high_threshold: float,
    medium_threshold: float | None = None,
) -> str:
    """Map predicted churn probability into High / Medium / Low Risk tiers."""
    med_thresh = medium_threshold if medium_threshold is not None else round(high_threshold * 0.50, 4)
    if prob >= high_threshold:
        return "High Risk"
    if prob >= med_thresh:
        return "Medium Risk"
    return "Low Risk"


def recommend_retention_action(row: pd.Series | dict[str, Any], risk_category: str) -> str:
    """Return personalized FinTech retention action tailored to customer friction & dormancy signals."""
    if risk_category == "Low Risk":
        if int(row.get("auto_save_enabled", 0)) == 0:
            return "Standard engagement: Auto-Save enrollment nudge"
        return "Standard engagement: Loyalty milestone reward"

    failed_pay = float(row.get("failed_payments_6m", 0))
    tickets = float(row.get("support_tickets_6m", 0))
    login_days = float(row.get("days_since_last_login", 0))
    tenure = float(row.get("account_tenure_months", 0))
    auto_save = int(row.get("auto_save_enabled", 0))

    if failed_pay >= 2 and tickets >= 2:
        return "Immediate Concierge Outreach: Resolve payment errors + priority ticket escalation + fee waiver"
    if failed_pay >= 1:
        return "Payment Recovery Campaign: Instant UPI/autopay retry fix + Rs 150 cashback credit"
    if tickets >= 2:
        return "Service Recovery Call: Dedicated RM resolution + goodwill interest bonus"
    if login_days >= 21:
        return "Dormancy Win-Back Offer: App re-engagement push + limited-time savings boost"
    if tenure <= 6:
        return "Early-Tenure Onboarding Care: Guided goal setup + first-deposit reward"
    if auto_save == 0:
        return "Habit Stickiness Nudge: Enable Auto-Save & Savings Goal for bonus yield"
    return "Targeted Retention Offer: Personalized cashback & RM check-in"


def generate_evaluation_plots(
    y_test: np.ndarray | pd.Series,
    test_probs_by_model: dict[str, np.ndarray],
    best_model_name: str,
    val_sweep_df: pd.DataFrame,
    selected_threshold: float,
    f1_threshold: float,
    risk_report_df: pd.DataFrame,
    feature_importance_df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate ROC/PR, threshold optimization, confusion matrix/risk tiers, and feature importance charts."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    y_arr = np.asarray(y_test, dtype=int)

    # 1. Model Comparison: ROC & PR Curves
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    colors = ["#1F4E78", "#2A9D8F", "#E9C46A", "#E76F51", "#6C5B7B"]
    for idx, (mname, probs) in enumerate(test_probs_by_model.items()):
        c = colors[idx % len(colors)]
        fpr, tpr, _ = roc_curve(y_arr, probs)
        roc_val = roc_auc_score(y_arr, probs)
        axes[0].plot(fpr, tpr, label=f"{mname} (AUC = {roc_val:.4f})", linewidth=2.2, color=c)

        prec, rec, _ = precision_recall_curve(y_arr, probs)
        pr_val = average_precision_score(y_arr, probs)
        axes[1].plot(rec, prec, label=f"{mname} (PR-AUC = {pr_val:.4f})", linewidth=2.2, color=c)

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Baseline (0.50)")
    axes[0].set_title("Test Set ROC Curve Comparison", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right", fontsize=8.5)

    baseline_pr = float(y_arr.mean())
    axes[1].axhline(baseline_pr, color="gray", linestyle="--", label=f"No-Skill Baseline ({baseline_pr:.3f})")
    axes[1].set_title("Test Set Precision-Recall Curve (Imbalanced Target)", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    p_roc = figures_dir / "06_model_comparison_roc_pr.png"
    fig.savefig(p_roc, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved.append(p_roc)

    # 2. Validation Threshold Optimization Curve
    fig, ax1 = plt.subplots(figsize=(11, 5.5))
    ax1.plot(val_sweep_df["threshold"], val_sweep_df["precision"], label="Precision", color="#1F4E78", linewidth=2)
    ax1.plot(val_sweep_df["threshold"], val_sweep_df["recall"], label="Recall", color="#2A9D8F", linewidth=2)
    ax1.plot(val_sweep_df["threshold"], val_sweep_df["f1_score"], label="F1-Score", color="#E76F51", linewidth=2.4)
    ax1.axvline(selected_threshold, color="#D9534F", linestyle="--", linewidth=1.8, label=f"Business Optimal ({selected_threshold:.2f})")
    if abs(f1_threshold - selected_threshold) >= 0.01:
        ax1.axvline(f1_threshold, color="#6C5B7B", linestyle=":", linewidth=1.8, label=f"F1 Optimal ({f1_threshold:.2f})")
    ax1.set_xlabel("Classification Probability Threshold")
    ax1.set_ylabel("Metric Score (0 - 1)")
    ax1.set_ylim(0, 1.02)

    ax2 = ax1.twinx()
    ax2.plot(
        val_sweep_df["threshold"],
        val_sweep_df["net_business_value_inr"] / 1000.0,
        label="Net Business Benefit (INR '000)",
        color="#264653",
        linestyle="-.",
        linewidth=2,
    )
    ax2.set_ylabel("Validation Net Savings (INR Thousands)")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.5)
    ax1.set_title(f"Validation Threshold Optimization ({best_model_name})", fontweight="bold")
    plt.tight_layout()
    p_thr = figures_dir / "07_threshold_optimization_curve.png"
    fig.savefig(p_thr, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved.append(p_thr)

    # 3. Final Test Confusion Matrix & Risk Tier Capture
    best_probs = test_probs_by_model[best_model_name]
    y_pred_opt = (best_probs >= selected_threshold).astype(int)
    cm = confusion_matrix(y_arr, y_pred_opt, labels=[0, 1])

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt=",d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Predicted Retained (0)", "Predicted Churn (1)"],
        yticklabels=["Actual Retained (0)", "Actual Churn (1)"],
        ax=axes[0],
        annot_kws={"size": 12, "weight": "bold"},
    )
    axes[0].set_title(f"Test Confusion Matrix ({best_model_name} @ t={selected_threshold:.2f})", fontweight="bold")

    tier_order = ["Low Risk", "Medium Risk", "High Risk"]
    tier_grp = (
        risk_report_df.groupby("risk_category")["actual_churn_90d"]
        .agg(["count", "mean", "sum"])
        .reindex(tier_order)
    )
    tier_colors = ["#2A9D8F", "#E9C46A", "#D9534F"]
    bars = axes[1].bar(tier_grp.index, tier_grp["mean"] * 100.0, color=tier_colors, width=0.52)
    for bar, (_, row) in zip(bars, tier_grp.iterrows()):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            row["mean"] * 100.0 + 0.6,
            f"{row['mean']*100:.2f}% churn\n({int(row['count']):,} cust | {int(row['sum']):,} churns)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    axes[1].set_title("Customer Risk Segmentation: Observed Churn Rate by Tier", fontweight="bold")
    axes[1].set_ylabel("Actual Churn Rate (%)")
    axes[1].set_ylim(0, max(tier_grp["mean"] * 100.0) * 1.28)

    plt.tight_layout()
    p_cm = figures_dir / "08_confusion_matrix_and_risk_tiers.png"
    fig.savefig(p_cm, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved.append(p_cm)

    # 4. Top Feature Importance
    top_fi = feature_importance_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.barh(top_fi["feature"], top_fi["importance"], color="#1F4E78")
    for i, val in enumerate(top_fi["importance"]):
        ax.text(val + top_fi["importance"].max() * 0.015, i, f"{val:.4f}", va="center", fontsize=8.5)
    ax.set_title(f"Top 15 Feature Importances ({best_model_name})", fontweight="bold")
    ax.set_xlabel("Relative Importance")
    ax.set_xlim(0, top_fi["importance"].max() * 1.18)
    plt.tight_layout()
    p_fi = figures_dir / "09_feature_importance.png"
    fig.savefig(p_fi, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved.append(p_fi)

    return saved
