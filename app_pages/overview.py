"""Portfolio overview & Exploratory Data Analysis page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.utils import get_eda_summary, load_cleaned_customers, load_risk_report
from config.settings import FIGURES_DIR


def _reset_overview_filters() -> None:
    st.session_state.ov_regions = []
    st.session_state.ov_plans = []
    st.session_state.ov_risks = []


df = load_cleaned_customers()
risk_df = load_risk_report()
eda = get_eda_summary()

# Top filter bar bound to query params
with st.container(horizontal=True, vertical_alignment="center"):
    st.caption(
        "Interactive exploratory view of 100,000 savings accounts after sentinel cleanup and MICE imputation."
    )
    st.button(
        "Reset filters",
        icon=":material/restart_alt:",
        type="tertiary",
        on_click=_reset_overview_filters,
    )

with st.container(horizontal=True, vertical_alignment="center"):
    selected_regions = st.pills(
        "Region",
        sorted(df["region"].unique().tolist()),
        selection_mode="multi",
        key="ov_regions",
        bind="query-params",
    )
    selected_plans = st.pills(
        "App plan",
        ["Basic", "Plus", "Premium"],
        selection_mode="multi",
        key="ov_plans",
        bind="query-params",
    )
    selected_risks = st.pills(
        "Risk segment",
        ["Low", "Medium", "High"],
        selection_mode="multi",
        key="ov_risks",
        bind="query-params",
    )

filtered = df
if selected_regions:
    filtered = filtered[filtered["region"].isin(selected_regions)]
if selected_plans:
    filtered = filtered[filtered["app_plan"].isin(selected_plans)]
if selected_risks:
    filtered = filtered[filtered["risk_segment"].isin(selected_risks)]

if filtered.empty:
    st.warning("No customers match the active filter combination. Reset filters to view portfolio metrics.")
    st.stop()

filtered_risk = risk_df[risk_df["customer_id"].isin(filtered["customer_id"])]
churn_rate = float(filtered["churn_90d"].mean() * 100.0)
high_risk_share = float((filtered_risk["risk_category"] == "High Risk").mean() * 100.0)
avg_bal = float(filtered["average_balance_inr"].mean())

# KPI Cards
with st.grid(4, row_height=135):
    st.metric(
        "Customers in view",
        f"{len(filtered):,}",
        border=True,
        height="stretch",
        help="Total cleaned savings accounts matching current filters.",
    )
    st.metric(
        "90-day churn rate",
        f"{churn_rate:.2f}%",
        f"{churn_rate - 5.0:+.2f} pp vs portfolio",
        delta_color="inverse",
        border=True,
        height="stretch",
        help="Observed 90-day churn rate against the 5.00% overall baseline.",
    )
    st.metric(
        "High-risk cohort share",
        f"{high_risk_share:.2f}%",
        border=True,
        height="stretch",
        help="Share of accounts flagged High Risk by the ML threshold model.",
    )
    st.metric(
        "Mean account balance",
        f"Rs {avg_bal:,.0f}",
        border=True,
        height="stretch",
        help="Average winsorized & imputed savings account balance in INR.",
    )

st.space("small")

# Primary analytical charts using ECharts + dataframe sources
col_left, col_right = st.columns(2)

with col_left:
    with st.container(border=True):
        st.markdown("**Churn rate by risk segment and app plan**")
        seg_plan = (
            filtered.groupby(["risk_segment", "app_plan"])["churn_90d"]
            .mean()
            .reset_index()
        )
        wide_seg = (
            seg_plan.pivot(index="risk_segment", columns="app_plan", values="churn_90d")
            .reindex(["Low", "Medium", "High"])
            .reset_index()
        )
        for col in ["Basic", "Plus", "Premium"]:
            if col not in wide_seg.columns:
                wide_seg[col] = 0.0
        wide_seg = wide_seg[["risk_segment", "Basic", "Plus", "Premium"]].fillna(0.0)
        st.echarts_chart(
            {
                "legend": {},
                "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                "dataset": {"source": wide_seg},
                "xAxis": {"type": "category"},
                "yAxis": {"axisLabel": {"formatter": "percent"}},
                "series": [
                    {"type": "bar", "name": "Basic", "encode": {"x": "risk_segment", "y": "Basic"}},
                    {"type": "bar", "name": "Plus", "encode": {"x": "risk_segment", "y": "Plus"}},
                    {"type": "bar", "name": "Premium", "encode": {"x": "risk_segment", "y": "Premium"}},
                ],
            },
            height=320,
            alt="Churn rate by risk segment and app plan showing High Risk above 12 percent",
        )

with col_right:
    with st.container(border=True):
        st.markdown("**Friction escalation: failed payments (6m) vs churn rate**")
        fp_df = (
            filtered.assign(failed_bin=filtered["failed_payments_6m"].clip(upper=4).astype(int).astype(str))
            .groupby("failed_bin")["churn_90d"]
            .agg(["count", "mean"])
            .reindex(["0", "1", "2", "3", "4"])
            .fillna(0.0)
            .reset_index()
        )
        fp_df["failed_bin"] = fp_df["failed_bin"].replace({"4": "4+"})
        fp_df = fp_df.rename(columns={"failed_bin": "Failed payments", "mean": "Churn rate"})
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                "dataset": {"source": fp_df},
                "xAxis": {"type": "category"},
                "yAxis": {"axisLabel": {"formatter": "percent"}},
                "series": [
                    {
                        "type": "bar",
                        "name": "Churn rate",
                        "encode": {"x": "Failed payments", "y": "Churn rate", "tooltip": ["Churn rate", "count"]},
                    }
                ],
            },
            height=320,
            alt="Churn rate rising sharply from 3.4 percent at zero failed payments to over 39 percent at 4 plus",
        )

col_a, col_b = st.columns(2)
with col_a:
    with st.container(border=True):
        st.markdown("**Dormancy progression by days since last login**")
        bins = pd.cut(
            filtered["days_since_last_login"],
            bins=[-1, 7, 15, 30, 60, 90],
            labels=["0-7d", "8-15d", "16-30d", "31-60d", "61-90d"],
        )
        login_df = (
            filtered.groupby(bins, observed=False)["churn_90d"]
            .agg(["count", "mean"])
            .fillna(0.0)
            .reset_index()
            .rename(columns={"days_since_last_login": "Inactivity window", "mean": "Churn rate"})
        )
        login_df["Inactivity window"] = login_df["Inactivity window"].astype(str)
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                "dataset": {"source": login_df},
                "xAxis": {"type": "category"},
                "yAxis": {"axisLabel": {"formatter": "percent"}},
                "series": [
                    {
                        "type": "line",
                        "name": "Churn rate",
                        "smooth": True,
                        "areaStyle": {"opacity": 0.15},
                        "encode": {"x": "Inactivity window", "y": "Churn rate"},
                    }
                ],
            },
            height=300,
            alt="Churn rate climbing steadily across login inactivity windows up to 61 to 90 days",
        )

with col_b:
    with st.container(border=True):
        st.markdown("**Tenure retention & auto-save stickiness**")
        ten_bins = pd.cut(
            filtered["account_tenure_months"],
            bins=[0, 6, 12, 24, 48, 72],
            labels=["0-6m", "7-12m", "13-24m", "25-48m", "49-72m"],
        )
        ten_df = (
            filtered.groupby([ten_bins, "auto_save_enabled"], observed=False)["churn_90d"]
            .mean()
            .reset_index()
            .pivot(index="account_tenure_months", columns="auto_save_enabled", values="churn_90d")
            .fillna(0.0)
            .reset_index()
            .rename(columns={"account_tenure_months": "Tenure", 0: "Auto-Save Off", 1: "Auto-Save On"})
        )
        ten_df["Tenure"] = ten_df["Tenure"].astype(str)
        for col in ["Auto-Save Off", "Auto-Save On"]:
            if col not in ten_df.columns:
                ten_df[col] = 0.0
        st.echarts_chart(
            {
                "legend": {},
                "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                "dataset": {"source": ten_df[["Tenure", "Auto-Save Off", "Auto-Save On"]]},
                "xAxis": {"type": "category"},
                "yAxis": {"axisLabel": {"formatter": "percent"}},
                "series": [
                    {"type": "bar", "name": "Auto-Save Off", "encode": {"x": "Tenure", "y": "Auto-Save Off"}},
                    {"type": "bar", "name": "Auto-Save On", "encode": {"x": "Tenure", "y": "Auto-Save On"}},
                ],
            },
            height=300,
            alt="Churn rate decreasing with longer account tenure and consistently lower when Auto-Save is enabled",
        )

# Statistical Significance & Imputation Summary Tabs
with st.container(border=True):
    st.subheader("Statistical significance & imputation proof", anchor=False)
    stat_view = st.segmented_control(
        "Statistical view",
        ["Categorical (Chi-Square)", "Numeric (Mann-Whitney U)", "Imputation benchmark"],
        default="Categorical (Chi-Square)",
        required=True,
        label_visibility="collapsed",
    )

    if stat_view == "Categorical (Chi-Square)":
        cat_df = pd.DataFrame(eda["statistical_tests"]["categorical_tests"])[
            ["feature", "chi2_stat", "dof", "p_value", "cramers_v", "significant_alpha_0_05"]
        ]
        st.dataframe(
            cat_df,
            hide_index=True,
            column_config={
                "feature": "Feature",
                "chi2_stat": st.column_config.NumberColumn("Chi2 statistic", format="%.2f"),
                "dof": "DoF",
                "p_value": st.column_config.NumberColumn("p-value", format="%.2e"),
                "cramers_v": st.column_config.NumberColumn("Cramer's V", format="%.4f"),
                "significant_alpha_0_05": "Significant (p < 0.05)",
            },
            alt="Chi-Square independence tests showing risk segment, friction, tenure, and auto-save are highly significant",
        )
    elif stat_view == "Numeric (Mann-Whitney U)":
        num_df = pd.DataFrame(eda["statistical_tests"]["numeric_tests"])[
            [
                "feature",
                "churned_mean",
                "retained_mean",
                "mann_whitney_p",
                "welch_p",
                "rank_biserial_effect",
                "significant_alpha_0_05",
            ]
        ]
        st.dataframe(
            num_df,
            hide_index=True,
            column_config={
                "feature": "Feature",
                "churned_mean": st.column_config.NumberColumn("Churned mean", format="%.2f"),
                "retained_mean": st.column_config.NumberColumn("Retained mean", format="%.2f"),
                "mann_whitney_p": st.column_config.NumberColumn("Mann-Whitney p", format="%.2e"),
                "welch_p": st.column_config.NumberColumn("Welch t p", format="%.2e"),
                "rank_biserial_effect": st.column_config.NumberColumn("Effect size (r)", format="%.4f"),
                "significant_alpha_0_05": "Significant (p < 0.05)",
            },
            alt="Mann-Whitney U and Welch t-tests comparing churned and retained numeric distributions",
        )
    else:
        bench_num = eda.get("imputation_benchmark", {}).get("numeric", {})
        if bench_num:
            bdf = pd.DataFrame.from_dict(bench_num, orient="index").reset_index().rename(columns={"index": "feature"})
            st.dataframe(
                bdf,
                hide_index=True,
                column_config={
                    "feature": "Feature",
                    "masked_count": "Holdout masked",
                    "median_rmse": st.column_config.NumberColumn("Median RMSE", format="%.2f"),
                    "mice_rmse": st.column_config.NumberColumn("MICE RMSE", format="%.2f"),
                    "rmse_improvement_pct": st.column_config.NumberColumn("RMSE gain %", format="%.2f%%"),
                    "median_mae": st.column_config.NumberColumn("Median MAE", format="%.2f"),
                    "mice_mae": st.column_config.NumberColumn("MICE MAE", format="%.2f"),
                    "mae_improvement_pct": st.column_config.NumberColumn("MAE gain %", format="%.2f%%"),
                },
                alt="Benchmark comparing median imputation against MICE IterativeImputer on holdout masked values",
            )
        app_bench = eda.get("imputation_benchmark", {}).get("categorical", {}).get("app_plan")
        if app_bench:
            st.caption(
                f"Categorical classifier imputer for app_plan: {app_bench['classifier_accuracy']*100:.2f}% accuracy "
                f"vs {app_bench['mode_accuracy']*100:.2f}% naive mode baseline (+{app_bench['accuracy_gain_pp']:.2f} pp)."
            )

corr_img = FIGURES_DIR / "04_correlation_heatmap.png"
if corr_img.exists():
    exp = st.expander("View correlation matrix figure", icon=":material/grid_on:", on_change="rerun")
    if exp.open:
        with exp:
            st.image(
                str(corr_img),
                alt="Triangular correlation heatmap of numeric and engineered FinTech features",
            )
