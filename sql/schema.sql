-- MySQL Schema for FinTech Savings Account Dormancy & Churn Analytics

CREATE DATABASE IF NOT EXISTS fintech_churn_db;
USE fintech_churn_db;

DROP TABLE IF EXISTS customer_churn_predictions;
DROP TABLE IF EXISTS customers_cleaned;

CREATE TABLE customers_cleaned (
    customer_id VARCHAR(16) NOT NULL PRIMARY KEY,
    age INT NOT NULL,
    region VARCHAR(32) NOT NULL,
    employment_type VARCHAR(32) NOT NULL,
    annual_income_inr DOUBLE NOT NULL,
    account_tenure_months INT NOT NULL,
    app_plan VARCHAR(32) NOT NULL,
    risk_segment VARCHAR(16) NOT NULL,
    monthly_transactions INT NOT NULL,
    monthly_spend_inr DOUBLE NOT NULL,
    average_balance_inr DOUBLE NOT NULL,
    failed_payments_6m INT NOT NULL,
    support_tickets_6m INT NOT NULL,
    days_since_last_login INT NOT NULL,
    has_savings_goal TINYINT NOT NULL,
    auto_save_enabled TINYINT NOT NULL,
    churn_90d TINYINT NOT NULL,
    -- Data quality & engineered features
    age_invalid_flag TINYINT NOT NULL DEFAULT 0,
    login_sentinel_flag TINYINT NOT NULL DEFAULT 0,
    employment_missing_flag TINYINT NOT NULL DEFAULT 0,
    app_plan_missing_flag TINYINT NOT NULL DEFAULT 0,
    spend_without_txn_flag TINYINT NOT NULL DEFAULT 0,
    engagement_score DOUBLE NOT NULL,
    friction_index DOUBLE NOT NULL,
    balance_to_income_ratio DOUBLE NOT NULL,
    spend_to_income_ratio DOUBLE NOT NULL,
    spend_per_transaction DOUBLE NOT NULL,
    savings_commitment_score TINYINT NOT NULL,
    INDEX idx_churn_90d (churn_90d),
    INDEX idx_risk_segment (risk_segment),
    INDEX idx_region (region),
    INDEX idx_app_plan (app_plan)
);

CREATE TABLE customer_churn_predictions (
    customer_id VARCHAR(16) NOT NULL PRIMARY KEY,
    churn_probability DOUBLE NOT NULL,
    predicted_churn TINYINT NOT NULL,
    risk_category VARCHAR(16) NOT NULL,
    actual_churn_90d TINYINT NOT NULL,
    recommended_action VARCHAR(128) NOT NULL,
    model_name VARCHAR(64) NOT NULL,
    decision_threshold DOUBLE NOT NULL,
    INDEX idx_risk_category (risk_category),
    INDEX idx_predicted_churn (predicted_churn),
    CONSTRAINT fk_pred_customer
        FOREIGN KEY (customer_id) REFERENCES customers_cleaned (customer_id)
        ON DELETE CASCADE
);
