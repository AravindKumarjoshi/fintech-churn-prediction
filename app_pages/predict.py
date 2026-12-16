"""Real-time customer churn predictor, what-if simulator, and batch CSV scorer."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.utils import get_model_metadata, predict_batch_customers, predict_single_customer

meta = get_model_metadata()

mode = st.segmented_control(
    "Prediction mode",
    ["Single customer scoring", "Batch CSV scoring"],
    default="Single customer scoring",
    required=True,
    label_visibility="collapsed",
)

if mode == "Single customer scoring":
    left_col, right_col = st.columns([1.25, 1.0])

    with left_col:
        with st.form("single_customer_form"):
            st.subheader("Customer profile & activity", anchor=False)
            c1, c2 = st.columns(2)
            with c1:
                age = st.number_input("Customer age (years)", min_value=18, max_value=85, value=34)
                region = st.selectbox("Region", ["Metro", "Tier 1", "Tier 2", "Rural"])
                employment_type = st.selectbox(
                    "Employment type",
                    ["Salaried", "Self-employed", "Gig/Contract", "Student", "Unemployed", "Undisclosed"],
                )
                annual_income = st.number_input(
                    "Annual income (INR)", min_value=12000.0, max_value=500000.0, value=52000.0, step=2000.0
                )
                account_tenure = st.slider("Account tenure (months)", min_value=1, max_value=72, value=12)
                app_plan = st.segmented_control(
                    "App plan", ["Basic", "Plus", "Premium"], default="Basic", required=True
                )
            with c2:
                risk_segment = st.segmented_control(
                    "Risk segment", ["Low", "Medium", "High"], default="Medium", required=True
                )
                monthly_txns = st.slider("Monthly transactions", min_value=0, max_value=30, value=5)
                monthly_spend = st.number_input(
                    "Monthly spend (INR)", min_value=0.0, max_value=25000.0, value=650.0, step=50.0
                )
                avg_balance = st.number_input(
                    "Average balance (INR)", min_value=500.0, max_value=200000.0, value=7200.0, step=500.0
                )
                failed_payments = st.slider("Failed payments (last 6m)", min_value=0, max_value=7, value=1)
                support_tickets = st.slider("Support tickets (last 6m)", min_value=0, max_value=9, value=1)

            c3, c4, c5 = st.columns(3)
            with c3:
                days_since_login = st.slider("Days since last login", min_value=0, max_value=90, value=14)
            with c4:
                has_savings_goal = st.checkbox("Has savings goal", value=False)
            with c5:
                auto_save_enabled = st.checkbox("Auto-save enabled", value=False)

            submitted = st.form_submit_button("Predict churn risk", type="primary", width="stretch")

    payload = {
        "customer_id": "FS999999",
        "age": int(age),
        "region": region,
        "employment_type": None if employment_type == "Undisclosed" else employment_type,
        "annual_income_inr": float(annual_income),
        "account_tenure_months": int(account_tenure),
        "app_plan": app_plan,
        "risk_segment": risk_segment,
        "monthly_transactions": int(monthly_txns),
        "monthly_spend_inr": float(monthly_spend),
        "average_balance_inr": float(avg_balance),
        "failed_payments_6m": float(failed_payments),
        "support_tickets_6m": int(support_tickets),
        "days_since_last_login": float(days_since_login),
        "has_savings_goal": int(has_savings_goal),
        "auto_save_enabled": int(auto_save_enabled),
    }

    if submitted or "last_prediction" not in st.session_state:
        st.session_state.last_prediction = predict_single_customer(payload)
        st.session_state.last_payload = payload

    pred = st.session_state.last_prediction
    active_payload = st.session_state.last_payload
    prob_pct = round(pred["churn_probability"] * 100.0, 2)
    tier = pred["risk_category"]

    with right_col:
        with st.container(border=True):
            st.subheader("Prediction output", anchor=False)
            m1, m2 = st.columns(2)
            m1.metric(
                "Predicted 90d churn probability",
                f"{prob_pct:.2f}%",
                border=True,
                height="stretch",
            )
            m2.metric(
                "Assigned risk tier",
                tier,
                f"Threshold: {pred['decision_threshold']*100:.0f}%",
                delta_color="off",
                border=True,
                height="stretch",
            )

            st.echarts_chart(
                {
                    "series": [
                        {
                            "type": "gauge",
                            "min": 0,
                            "max": 100,
                            "axisLine": {
                                "lineStyle": {
                                    "width": 14,
                                    "color": [
                                        [meta["medium_risk_threshold"], "#059669"],
                                        [meta["high_risk_threshold"], "#D97706"],
                                        [1, "#DC2626"],
                                    ],
                                }
                            },
                            "detail": {"valueAnimation": True, "formatter": "{value}%", "fontSize": 22},
                            "data": [{"value": prob_pct, "name": "Churn risk"}],
                        }
                    ]
                },
                height=250,
                alt=f"Churn risk gauge showing {prob_pct:.2f} percent probability in {tier}",
            )

            if tier == "High Risk":
                st.error(pred["recommended_action"], title="High-risk intervention required", icon=":material/warning:")
            elif tier == "Medium Risk":
                st.warning(pred["recommended_action"], title="Proactive monitoring & nudge", icon=":material/notifications_active:")
            else:
                st.success(pred["recommended_action"], title="Healthy account retention", icon=":material/verified:")

        # What-if retention lever simulation
        with st.container(border=True):
            st.markdown("**What-if retention simulation**")
            sim_rows = []
            scenarios = [
                ("Current profile", active_payload),
                (
                    "Enable Auto-Save + Goal",
                    {**active_payload, "auto_save_enabled": 1, "has_savings_goal": 1},
                ),
                (
                    "Resolve failed payments (=0)",
                    {**active_payload, "failed_payments_6m": 0.0},
                ),
                (
                    "Full recovery (0 friction + Auto-Save + active login)",
                    {
                        **active_payload,
                        "failed_payments_6m": 0.0,
                        "support_tickets_6m": 0,
                        "days_since_last_login": 3.0,
                        "auto_save_enabled": 1,
                        "has_savings_goal": 1,
                    },
                ),
            ]
            for label, sc_payload in scenarios:
                res = predict_single_customer(sc_payload)
                sim_rows.append(
                    {
                        "Scenario": label,
                        "Churn prob": res["churn_probability"],
                        "Risk tier": res["risk_category"],
                    }
                )
            sim_df = pd.DataFrame(sim_rows)
            st.dataframe(
                sim_df,
                hide_index=True,
                column_config={
                    "Churn prob": st.column_config.ProgressColumn(
                        "Predicted churn probability",
                        min_value=0.0,
                        max_value=1.0,
                        format="percent",
                    ),
                },
                alt="Comparison of churn probability across simulated retention interventions",
            )

else:
    with st.container(border=True):
        st.subheader("Upload customer CSV for batch scoring", anchor=False)
        st.caption(
            "Upload a CSV containing the 15 customer feature columns (missing values and sentinels are handled automatically)."
        )
        uploaded = st.file_uploader("Upload customer CSV", type=["csv"])
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
            scored_df = predict_batch_customers(batch_df)
            st.success(f"Scored {len(scored_df):,} customers cleanly.", icon=":material/check_circle:")
            st.dataframe(
                scored_df.head(100),
                hide_index=True,
                column_config={
                    "churn_probability": st.column_config.ProgressColumn(
                        "Churn prob", min_value=0.0, max_value=1.0, format="percent"
                    )
                },
                alt="Preview of batch-scored customer churn probabilities and recommended actions",
            )
            st.download_button(
                "Download scored customer CSV",
                data=scored_df.to_csv(index=False).encode("utf-8"),
                file_name="batch_churn_predictions.csv",
                mime="text/csv",
                icon=":material/download:",
                type="primary",
            )
        else:
            st.info(
                "Upload any CSV matching the FinTech savings schema (15 customer feature columns) to score churn probabilities and recommended actions.",
                icon=":material/upload_file:",
            )
