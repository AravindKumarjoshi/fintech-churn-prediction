-- Analytical SQL Queries for FinTech Savings Account Dormancy & Churn

-- 1. Overall Churn Rate & Portfolio Snapshot
SELECT
    COUNT(*) AS total_customers,
    SUM(churn_90d) AS churned_customers,
    ROUND(AVG(churn_90d) * 100, 2) AS churn_rate_pct,
    ROUND(AVG(average_balance_inr), 2) AS avg_balance_inr,
    ROUND(AVG(monthly_spend_inr), 2) AS avg_monthly_spend_inr
FROM customers_cleaned;

-- 2. Churn Rate by Risk Segment & App Plan
SELECT
    risk_segment,
    app_plan,
    COUNT(*) AS customer_count,
    SUM(churn_90d) AS churn_count,
    ROUND(AVG(churn_90d) * 100, 2) AS churn_rate_pct,
    ROUND(AVG(failed_payments_6m), 2) AS avg_failed_payments,
    ROUND(AVG(support_tickets_6m), 2) AS avg_support_tickets
FROM customers_cleaned
GROUP BY risk_segment, app_plan
ORDER BY churn_rate_pct DESC;

-- 3. Impact of Savings Features (Goal & Auto-Save) on Churn
SELECT
    has_savings_goal,
    auto_save_enabled,
    COUNT(*) AS customers,
    ROUND(AVG(churn_90d) * 100, 2) AS churn_rate_pct,
    ROUND(AVG(average_balance_inr), 2) AS avg_balance_inr
FROM customers_cleaned
GROUP BY has_savings_goal, auto_save_enabled
ORDER BY churn_rate_pct DESC;

-- 4. Churn Rate by Login Inactivity Bucket
SELECT
    CASE
        WHEN days_since_last_login <= 7 THEN '0-7 days (Active)'
        WHEN days_since_last_login <= 15 THEN '8-15 days (Warm)'
        WHEN days_since_last_login <= 30 THEN '16-30 days (Cooling)'
        WHEN days_since_last_login <= 60 THEN '31-60 days (At-Risk)'
        ELSE '61+ days (Dormancy Alert)'
    END AS inactivity_bucket,
    COUNT(*) AS customers,
    ROUND(AVG(churn_90d) * 100, 2) AS churn_rate_pct
FROM customers_cleaned
GROUP BY inactivity_bucket
ORDER BY churn_rate_pct DESC;

-- 5. Regional & Employment Breakdown
SELECT
    region,
    employment_type,
    COUNT(*) AS customers,
    ROUND(AVG(churn_90d) * 100, 2) AS churn_rate_pct
FROM customers_cleaned
GROUP BY region, employment_type
ORDER BY churn_rate_pct DESC
LIMIT 15;

-- 6. High-Risk Customers Requiring Immediate Retention Outreach
SELECT
    p.customer_id,
    c.region,
    c.app_plan,
    c.risk_segment,
    c.average_balance_inr,
    c.failed_payments_6m,
    c.support_tickets_6m,
    c.days_since_last_login,
    ROUND(p.churn_probability, 4) AS churn_probability,
    p.risk_category,
    p.recommended_action
FROM customer_churn_predictions p
JOIN customers_cleaned c ON p.customer_id = c.customer_id
WHERE p.risk_category = 'High Risk'
ORDER BY p.churn_probability DESC, c.average_balance_inr DESC
LIMIT 50;
