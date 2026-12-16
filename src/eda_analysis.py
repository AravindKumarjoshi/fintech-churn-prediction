"""Exploratory Data Analysis (EDA), Statistical Significance Testing, and Chart Generation.

Generates:
- Dataset structure, memory footprint, dtypes, missingness & anomaly breakdown
- Univariate, bivariate, and multivariate churn analyses
- Statistical significance tests:
  * Chi-Square test of independence + Cramer's V for categorical/binary features
  * Mann-Whitney U test & Welch's t-test for continuous/count features
- High-resolution figures saved to ``reports/figures/``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from config.settings import EDA_SUMMARY_PATH, FIGURES_DIR, TARGET_COL
from src.data_cleaning import DataAuditReport

sns.set_theme(style="whitegrid", context="notebook")
PALETTE_CHURN = {0: "#1F4E78", 1: "#D9534F"}
ACCENT_BLUE = "#1F4E78"
ACCENT_TEAL = "#2A9D8F"
ACCENT_RED = "#D9534F"
ACCENT_AMBER = "#E9C46A"


def cramers_v(confusion_matrix: pd.DataFrame) -> float:
    """Compute bias-corrected Cramer's V effect size from contingency table."""
    chi2 = stats.chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.to_numpy().sum()
    r, k = confusion_matrix.shape
    if n <= 1 or min(r - 1, k - 1) <= 0:
        return 0.0
    phi2 = chi2 / n
    phi2corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    rcorr = r - ((r - 1) ** 2) / (n - 1)
    kcorr = k - ((k - 1) ** 2) / (n - 1)
    denom = min(kcorr - 1, rcorr - 1)
    return float(np.sqrt(phi2corr / denom)) if denom > 0 else 0.0


def run_statistical_tests(df: pd.DataFrame) -> dict[str, Any]:
    """Run Chi-Square tests (categoricals) and Mann-Whitney U + Welch t-test (numerics)."""
    cat_features = [
        "region",
        "employment_type",
        "app_plan",
        "risk_segment",
        "has_savings_goal",
        "auto_save_enabled",
        "employment_missing_flag",
        "early_tenure_flag",
        "has_any_friction",
    ]
    num_features = [
        "age",
        "annual_income_inr",
        "account_tenure_months",
        "monthly_transactions",
        "monthly_spend_inr",
        "average_balance_inr",
        "failed_payments_6m",
        "support_tickets_6m",
        "days_since_last_login",
        "engagement_score",
        "friction_index",
        "savings_commitment_score",
    ]

    categorical_tests = []
    for col in cat_features:
        if col not in df.columns:
            continue
        ct = pd.crosstab(df[col], df[TARGET_COL])
        chi2, p_val, dof, _ = stats.chi2_contingency(ct)
        v = cramers_v(ct)
        rates = (
            df.groupby(col)[TARGET_COL]
            .agg(["count", "mean"])
            .assign(churn_pct=lambda x: (x["mean"] * 100).round(2))
        )
        categorical_tests.append(
            {
                "feature": col,
                "test": "Chi-Square Independence",
                "chi2_stat": round(float(chi2), 3),
                "dof": int(dof),
                "p_value": float(f"{p_val:.4e}"),
                "significant_alpha_0_05": bool(p_val < 0.05),
                "cramers_v": round(v, 4),
                "group_churn_pct": {str(k): float(val) for k, val in rates["churn_pct"].items()},
            }
        )

    numeric_tests = []
    churned = df[df[TARGET_COL] == 1]
    retained = df[df[TARGET_COL] == 0]
    for col in num_features:
        if col not in df.columns:
            continue
        x1 = churned[col].dropna()
        x0 = retained[col].dropna()
        u_stat, u_p = stats.mannwhitneyu(x1, x0, alternative="two-sided")
        t_stat, t_p = stats.ttest_ind(x1, x0, equal_var=False)
        # Rank-biserial correlation effect size
        n1, n0 = len(x1), len(x0)
        rank_biserial = float(1.0 - (2.0 * u_stat) / (n1 * n0))
        numeric_tests.append(
            {
                "feature": col,
                "test": "Mann-Whitney U & Welch t-test",
                "churned_mean": round(float(x1.mean()), 3),
                "retained_mean": round(float(x0.mean()), 3),
                "churned_median": round(float(x1.median()), 3),
                "retained_median": round(float(x0.median()), 3),
                "mann_whitney_u": round(float(u_stat), 1),
                "mann_whitney_p": float(f"{u_p:.4e}"),
                "welch_t_stat": round(float(t_stat), 3),
                "welch_p": float(f"{t_p:.4e}"),
                "significant_alpha_0_05": bool(u_p < 0.05),
                "rank_biserial_effect": round(rank_biserial, 4),
            }
        )

    return {"categorical_tests": categorical_tests, "numeric_tests": numeric_tests}


def generate_eda_charts(
    raw_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate clean, high-resolution EDA visualizations."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    # 1. Target Churn Distribution & Raw Missingness Overview
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    counts = cleaned_df[TARGET_COL].value_counts().sort_index()
    labels = ["Retained (0)", "Churned 90d (1)"]
    bars = axes[0].bar(labels, counts.values, color=[ACCENT_BLUE, ACCENT_RED], width=0.55)
    for bar, cnt in zip(bars, counts.values):
        pct = cnt / len(cleaned_df) * 100
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            cnt + 1400,
            f"{cnt:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    axes[0].set_title("Target Variable Distribution (churn_90d)", fontweight="bold")
    axes[0].set_ylabel("Customer Count")
    axes[0].set_ylim(0, counts.max() * 1.18)

    miss_pct = (raw_df.isna().mean() * 100).sort_values()
    miss_pct = miss_pct[miss_pct > 0]
    axes[1].barh(miss_pct.index, miss_pct.values, color=ACCENT_TEAL)
    for i, v in enumerate(miss_pct.values):
        axes[1].text(v + 0.08, i, f"{v:.2f}%", va="center", fontweight="bold")
    axes[1].set_title("Missing Value Rate Across Raw Features", fontweight="bold")
    axes[1].set_xlabel("Missing Percentage (%)")
    axes[1].set_xlim(0, miss_pct.max() * 1.25)

    plt.tight_layout()
    p1 = figures_dir / "01_target_and_missingness.png"
    fig.savefig(p1, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Churn Rate by Key Categorical Segments
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    cat_specs = [
        ("risk_segment", "Churn Rate by Risk Segment", ["Low", "Medium", "High"]),
        ("app_plan", "Churn Rate by App Plan", ["Basic", "Plus", "Premium"]),
        ("region", "Churn Rate by Region", ["Metro", "Tier 1", "Tier 2", "Rural"]),
        ("auto_save_enabled", "Churn Rate by Auto-Save Feature", [0, 1]),
    ]
    for ax, (col, title, order) in zip(axes.flat, cat_specs):
        grp = (
            cleaned_df.groupby(col)[TARGET_COL]
            .agg(["count", "mean"])
            .reindex(order)
        )
        x_labels = [
            f"{'Disabled' if k == 0 else 'Enabled'}" if col == "auto_save_enabled" else str(k)
            for k in grp.index
        ]
        vals = grp["mean"].values * 100
        bar_colors = [ACCENT_RED if v >= 8.0 else ACCENT_BLUE for v in vals]
        bars = ax.bar(x_labels, vals, color=bar_colors, width=0.55)
        ax.axhline(5.0, color="gray", linestyle="--", linewidth=1, label="Baseline 5.0%")
        for bar, v, c in zip(bars, vals, grp["count"].values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.25,
                f"{v:.2f}%\n(n={c:,})",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Churn Rate (%)")
        ax.set_ylim(0, max(vals) * 1.28)
        ax.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    p2 = figures_dir / "02_categorical_churn_drivers.png"
    fig.savefig(p2, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Behavioral & Friction Gradients (Failed Payments, Tickets, Login Recency, Tenure)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    fp = cleaned_df.assign(fp_bin=cleaned_df["failed_payments_6m"].clip(upper=4))
    fp_grp = fp.groupby("fp_bin")[TARGET_COL].agg(["count", "mean"])
    fp_labels = ["0", "1", "2", "3", "4+"]
    axes[0, 0].bar(fp_labels, fp_grp["mean"].values * 100, color=ACCENT_RED, width=0.55)
    for i, (v, c) in enumerate(zip(fp_grp["mean"].values * 100, fp_grp["count"].values)):
        axes[0, 0].text(i, v + 0.8, f"{v:.1f}%\n({c:,})", ha="center", fontsize=9, fontweight="bold")
    axes[0, 0].set_title("Churn Escalation by Failed Payments (6m)", fontweight="bold")
    axes[0, 0].set_ylabel("Churn Rate (%)")
    axes[0, 0].set_ylim(0, (fp_grp["mean"].max() * 100) * 1.25)

    st_bin = cleaned_df.assign(st_bin=cleaned_df["support_tickets_6m"].clip(upper=4))
    st_grp = st_bin.groupby("st_bin")[TARGET_COL].agg(["count", "mean"])
    axes[0, 1].bar(fp_labels, st_grp["mean"].values * 100, color="#E76F51", width=0.55)
    for i, (v, c) in enumerate(zip(st_grp["mean"].values * 100, st_grp["count"].values)):
        axes[0, 1].text(i, v + 0.6, f"{v:.1f}%\n({c:,})", ha="center", fontsize=9, fontweight="bold")
    axes[0, 1].set_title("Churn Escalation by Support Tickets (6m)", fontweight="bold")
    axes[0, 1].set_ylabel("Churn Rate (%)")
    axes[0, 1].set_ylim(0, (st_grp["mean"].max() * 100) * 1.25)

    login_bins = pd.cut(
        cleaned_df["days_since_last_login"],
        bins=[-1, 7, 15, 30, 60, 90],
        labels=["0-7d", "8-15d", "16-30d", "31-60d", "61-90d"],
    )
    lg_grp = cleaned_df.groupby(login_bins, observed=False)[TARGET_COL].agg(["count", "mean"])
    axes[1, 0].plot(lg_grp.index.astype(str), lg_grp["mean"].values * 100, marker="o", linewidth=2.5, color=ACCENT_BLUE)
    axes[1, 0].fill_between(range(len(lg_grp)), lg_grp["mean"].values * 100, alpha=0.15, color=ACCENT_BLUE)
    for i, (v, c) in enumerate(zip(lg_grp["mean"].values * 100, lg_grp["count"].values)):
        axes[1, 0].text(i, v + 1.0, f"{v:.1f}%\n({c:,})", ha="center", fontsize=9, fontweight="bold")
    axes[1, 0].set_title("Dormancy Curve: Churn by Days Since Last Login", fontweight="bold")
    axes[1, 0].set_ylabel("Churn Rate (%)")
    axes[1, 0].set_ylim(0, (lg_grp["mean"].max() * 100) * 1.25)

    ten_bins = pd.cut(
        cleaned_df["account_tenure_months"],
        bins=[0, 6, 12, 24, 48, 72],
        labels=["0-6m", "7-12m", "13-24m", "25-48m", "49-72m"],
    )
    tn_grp = cleaned_df.groupby(ten_bins, observed=False)[TARGET_COL].agg(["count", "mean"])
    axes[1, 1].bar(tn_grp.index.astype(str), tn_grp["mean"].values * 100, color=ACCENT_TEAL, width=0.55)
    for i, (v, c) in enumerate(zip(tn_grp["mean"].values * 100, tn_grp["count"].values)):
        axes[1, 1].text(i, v + 0.25, f"{v:.1f}%\n({c:,})", ha="center", fontsize=9, fontweight="bold")
    axes[1, 1].set_title("Retention Curve: Churn by Account Tenure", fontweight="bold")
    axes[1, 1].set_ylabel("Churn Rate (%)")
    axes[1, 1].set_ylim(0, (tn_grp["mean"].max() * 100) * 1.25)

    plt.tight_layout()
    p3 = figures_dir / "03_behavioral_churn_gradients.png"
    fig.savefig(p3, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Correlation Heatmap (Cleaned + Engineered Features)
    corr_cols = [
        "age",
        "annual_income_inr",
        "account_tenure_months",
        "monthly_transactions",
        "monthly_spend_inr",
        "average_balance_inr",
        "failed_payments_6m",
        "support_tickets_6m",
        "days_since_last_login",
        "engagement_score",
        "friction_index",
        "savings_commitment_score",
        TARGET_COL,
    ]
    corr_mat = cleaned_df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(12, 9.5))
    mask = np.triu(np.ones_like(corr_mat, dtype=bool))
    sns.heatmap(
        corr_mat,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-0.45,
        vmax=0.45,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Correlation Matrix: Core & Engineered FinTech Features", fontweight="bold")
    plt.tight_layout()
    p4 = figures_dir / "04_correlation_heatmap.png"
    fig.savefig(p4, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p4)

    # 5. Outlier Diagnostics Before vs After Cleaning (Boxplots / Log Distributions)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, col, title in zip(
        axes,
        ["annual_income_inr", "monthly_spend_inr", "average_balance_inr"],
        ["Annual Income (INR)", "Monthly Spend (INR)", "Average Balance (INR)"],
    ):
        sns.boxplot(
            data=cleaned_df,
            x=TARGET_COL,
            y=np.log1p(cleaned_df[col]),
            hue=TARGET_COL,
            palette=PALETTE_CHURN,
            legend=False,
            ax=ax,
        )
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Retained (0)", "Churned (1)"])
        ax.set_title(f"Log1p({title}) by Churn", fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("log1p(INR)")
    plt.tight_layout()
    p5 = figures_dir / "05_financial_distributions_by_churn.png"
    fig.savefig(p5, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p5)

    return saved_paths


def run_eda_and_save(
    raw_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    audit_report: DataAuditReport,
    imputation_benchmark: dict[str, Any] | None = None,
    summary_path: Path = EDA_SUMMARY_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Run statistical tests, generate figures, and save consolidated EDA JSON summary."""
    stat_results = run_statistical_tests(cleaned_df)
    figure_paths = generate_eda_charts(raw_df, cleaned_df, figures_dir=figures_dir)

    overall_churn_rate = float(cleaned_df[TARGET_COL].mean())
    mem_mb = round(float(raw_df.memory_usage(deep=True).sum() / (1024 * 1024)), 2)

    summary = {
        "dataset_overview": {
            "rows": int(len(cleaned_df)),
            "raw_columns": int(raw_df.shape[1]),
            "cleaned_columns": int(cleaned_df.shape[1]),
            "raw_memory_mb": mem_mb,
            "overall_churn_count": int(cleaned_df[TARGET_COL].sum()),
            "overall_retained_count": int((cleaned_df[TARGET_COL] == 0).sum()),
            "overall_churn_rate_pct": round(overall_churn_rate * 100, 2),
        },
        "data_quality_audit": audit_report.to_dict(),
        "imputation_benchmark": imputation_benchmark or {},
        "statistical_tests": stat_results,
        "generated_figures": [str(p) for p in figure_paths],
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
