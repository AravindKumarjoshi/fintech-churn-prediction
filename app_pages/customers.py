"""High-risk customer outreach queue & SQL analytics explorer."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from streamlit.typing import ButtonColumnClickState

from app.utils import load_risk_report
from src.db_mysql import query_sql_analytics


@st.dialog("Customer retention brief", position="right")
def _inspect_customer_dialog(customer_row: dict) -> None:
    st.markdown(f"### Customer `{customer_row['customer_id']}`")
    st.badge(
        customer_row["risk_category"],
        color="red" if customer_row["risk_category"] == "High Risk" else "orange",
    )
    st.table(
        {
            "Region": str(customer_row["region"]),
            "App plan": str(customer_row["app_plan"]),
            "Risk segment": str(customer_row["risk_segment"]),
            "Churn probability": f"{customer_row['churn_probability']*100:.2f}%",
            "Average balance": f"Rs {customer_row['average_balance_inr']:,.2f}",
            "Failed payments (6m)": str(int(customer_row["failed_payments_6m"])),
            "Support tickets (6m)": str(int(customer_row["support_tickets_6m"])),
            "Days since last login": str(int(customer_row["days_since_last_login"])),
            "Account tenure": f"{int(customer_row['account_tenure_months'])} months",
        },
        border="horizontal",
        width="content",
        alt=f"Detailed profile for customer {customer_row['customer_id']}",
    )
    st.info(str(customer_row["recommended_action"]), title="Recommended retention playbook")


risk_df = load_risk_report()

# Portfolio Risk Tier Summary Metrics
tier_summary = (
    risk_df.groupby("risk_category")["actual_churn_90d"]
    .agg(["count", "mean", "sum"])
    .reindex(["High Risk", "Medium Risk", "Low Risk"])
)

with st.grid(3, row_height=130):
    for tier_name in ["High Risk", "Medium Risk", "Low Risk"]:
        row = tier_summary.loc[tier_name]
        st.metric(
            f"{tier_name} cohort",
            f"{int(row['count']):,} customers",
            f"{row['mean']*100:.2f}% actual churn ({int(row['sum']):,} churns)",
            delta_color="off",
            border=True,
            height="stretch",
        )

st.space("small")

# Filter Toolbar + SQL Query Popover
with st.container(border=True):
    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader("SQL-backed customer outreach queue", anchor=False)
        with st.popover("SQL query", icon=":material/data_object:"):
            st.code(
                """SELECT p.customer_id, c.region, c.app_plan, c.risk_segment,
       c.average_balance_inr, c.failed_payments_6m, c.support_tickets_6m,
       c.days_since_last_login, p.churn_probability, p.risk_category,
       p.recommended_action
FROM customer_churn_predictions p
JOIN customers_cleaned c ON p.customer_id = c.customer_id
WHERE p.risk_category = 'High Risk'
ORDER BY p.churn_probability DESC, c.average_balance_inr DESC
LIMIT 200;""",
                language="sql",
            )

    f1, f2, f3, f4 = st.columns(4)
    with f1:
        tier_filter = st.segmented_control(
            "Risk tier",
            ["High Risk", "Medium Risk", "Low Risk"],
            default="High Risk",
            required=True,
        )
    with f2:
        region_filter = st.selectbox("Region", ["All", "Metro", "Tier 1", "Tier 2", "Rural"])
    with f3:
        plan_filter = st.selectbox("App plan", ["All", "Basic", "Plus", "Premium"])
    with f4:
        min_prob = st.slider("Minimum churn probability", 0.0, 0.9, 0.25 if tier_filter == "High Risk" else 0.0, 0.05)

    # Parameterized SQL query execution via MySQL/SQLite backend
    clauses = ["p.risk_category = :tier", "p.churn_probability >= :min_prob"]
    sql_params: dict[str, object] = {"tier": tier_filter, "min_prob": float(min_prob)}
    if region_filter != "All":
        clauses.append("c.region = :region")
        sql_params["region"] = region_filter
    if plan_filter != "All":
        clauses.append("c.app_plan = :app_plan")
        sql_params["app_plan"] = plan_filter
    where_sql = " AND ".join(clauses)

    sql = f"""
    SELECT p.customer_id, c.region, c.app_plan, c.risk_segment,
           c.account_tenure_months, c.average_balance_inr,
           c.failed_payments_6m, c.support_tickets_6m,
           c.days_since_last_login, p.churn_probability,
           p.risk_category, p.recommended_action
    FROM customer_churn_predictions p
    JOIN customers_cleaned c ON p.customer_id = c.customer_id
    WHERE {where_sql}
    ORDER BY p.churn_probability DESC, c.average_balance_inr DESC
    LIMIT 250
    """
    try:
        queue_df = query_sql_analytics(sql, params=sql_params)
    except Exception:
        # In-memory dataframe filter when SQL tables are unavailable
        queue_df = risk_df[risk_df["risk_category"] == tier_filter].copy()
        queue_df = queue_df[queue_df["churn_probability"] >= min_prob]
        if region_filter != "All":
            queue_df = queue_df[queue_df["region"] == region_filter]
        if plan_filter != "All":
            queue_df = queue_df[queue_df["app_plan"] == plan_filter]
        queue_df = queue_df.sort_values(["churn_probability", "average_balance_inr"], ascending=False).head(250)

    display_df = queue_df.copy()
    display_df["inspect"] = ":material/visibility: Inspect"

    st.dataframe(
        display_df,
        hide_index=True,
        column_config={
            "customer_id": st.column_config.TextColumn("Customer ID", pinned=True),
            "average_balance_inr": st.column_config.NumberColumn("Avg balance (INR)", format="Rs %.0f"),
            "churn_probability": st.column_config.ProgressColumn(
                "Churn prob", min_value=0.0, max_value=1.0, format="percent"
            ),
            "inspect": st.column_config.ButtonColumn("Details", key="cust_inspect_btn"),
        },
        alt="Top prioritized customers matching risk tier filters with recommended retention actions",
    )

    click_state: ButtonColumnClickState | None = st.session_state.get("cust_inspect_btn")
    if click_state is not None and not display_df.empty:
        clicked_row = display_df.iloc[int(click_state.row)].to_dict()
        _inspect_customer_dialog(clicked_row)

    st.download_button(
        f"Download {tier_filter} outreach queue ({len(queue_df)} rows)",
        data=queue_df.to_csv(index=False).encode("utf-8"),
        file_name=f"outreach_{tier_filter.lower().replace(' ', '_')}.csv",
        mime="text/csv",
        icon=":material/download:",
    )
