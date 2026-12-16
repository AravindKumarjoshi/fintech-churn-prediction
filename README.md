# FinTech Savings Account Dormancy & 90-Day Customer Churn Prediction

An end-to-end Machine Learning, SQL Analytics, and Streamlit Deployment solution built for the **GUVI | HCL AIML Mini Project**. The system predicts 90-day customer churn (`churn_90d`) across **100,000 savings accounts**, remediates real-world data anomalies with multivariate imputation, optimizes decision thresholds against retention economics, persists cleaned and scored records in MySQL, and serves real-time predictions via an interactive 4-page Streamlit application.

---

## Business Problem & Key Results

Digital banking platforms lose active depositors silently when engagement decays over 30–90 days. Because churn occurs in **5.00%** of accounts (`5,000` churned vs. `95,000` retained — a **19:1 class imbalance**), naive accuracy is misleading.

- **Selected Model:** Tuned `Logistic Regression` (`class_weight="balanced"`) achieving **ROC-AUC = 0.7379** and **PR-AUC = 0.1920** on the untouched 20,000-customer held-out test set (outperforming Logistic Regression + SMOTE, HistGradientBoosting, Extra Trees, and Random Forest).
- **Cost-Sensitive Threshold Optimization:** Swept validation probabilities (`0.05–0.90`) under FinTech unit economics (₹150 campaign offer cost vs. ₹2,500 expected churn loss at 35% save rate), identifying **Business Optimal Threshold = 0.81** (`30.08%` precision, `93.75%` accuracy) and **F1 Optimal Threshold = 0.70** (`32.50%` recall, `0.2418` F1).
- **Out-of-Sample Risk Stratification (100,000 accounts):**
  - **High Risk (`3,159` accounts):** **29.00%** observed churn rate (~5.8× portfolio baseline)
  - **Medium Risk (`44,684` accounts):** **6.68%** observed churn rate
  - **Low Risk (`52,157` accounts):** **2.11%** observed churn rate

---

## Engineering Highlights

### 1. Sentinel Cleanup & Advanced Null Imputation (Zero Leakage)
- **Sentinel Remediation:** Isolated `150` invalid age entries (`43` at age `0`, `107` at `110`/`125`), `50` extreme login spikes (`180`, `240`, `365`, `999` days showing only 2% churn vs. 36.4% for `61–90` days), and `87` spend-without-transaction anomalies with binary quality flags before imputation.
- **Informative Missingness (`MNAR`):** Missing `employment_type` (`2.54%`) exhibits significantly lower churn (`3.62%` vs. `5.04%`, $p = 0.0015$), so nulls are preserved explicitly as `"Undisclosed"` plus a missingness flag.
- **Model-Based Categorical Imputation:** Missing `app_plan` (`1.21%`) is predicted using a `HistGradientBoostingClassifier` trained on spending, transaction velocity, and balances (`+4.95 pp` accuracy over naive mode baseline).
- **Log-Space MICE (`IterativeImputer`):** Missing numeric attributes and converted sentinels are imputed jointly in `log1p`-space with domain clipping, beating simple median imputation RMSE by **21.10%** on `monthly_spend_inr`, **9.33%** on `average_balance_inr`, **9.15%** on `failed_payments_6m`, and **8.72%** on `annual_income_inr`.
- **IQR Outlier Handling:** Extreme right-skewed financial spikes are Winsorized at the training `99.5th` percentile rather than dropping valuable high-balance accounts.

### 2. Exploratory Data Analysis & Statistical Validation
- **Chi-Square & Cramér's V:** `risk_segment` ($\chi^2 = 1722.84, p \approx 0$), `has_any_friction` ($\chi^2 = 795.76, p = 4.50\times 10^{-175}$), `early_tenure_flag` ($\chi^2 = 333.49, p = 1.67\times 10^{-74}$), and `auto_save_enabled` ($\chi^2 = 169.10, p = 1.17\times 10^{-38}$) are highly significant; `region` ($p = 0.1978$) is not.
- **Mann-Whitney U & Welch's t-test:** Engineered `friction_index` ($r = -0.3373$), `failed_payments_6m` ($r = -0.2717$), `account_tenure_months` ($r = 0.2648$), `support_tickets_6m` ($r = -0.2162$), `engagement_score` ($r = 0.1660$), and `days_since_last_login` ($r = -0.1328$) drive churn significantly; `age` ($p = 0.3748$) does not.

---

## Project Structure

```text
fintech-churn-prediction/
├── .streamlit/config.toml        # Dual light/dark FinTech theme
├── app/utils.py                  # Cached model/data loaders & inference helpers
├── app_pages/
│   ├── overview.py               # Interactive EDA dashboard & statistical tests
│   ├── predict.py                # Real-time churn predictor, what-if & CSV batch scorer
│   ├── models.py                 # Model comparison & threshold ROI simulator
│   └── customers.py              # SQL-backed high-risk outreach queue & drawer
├── config/settings.py            # Centralized paths, parameters & DB config
├── data/
│   ├── raw/fintech_savings_dormancy.csv
│   └── processed/                # Cleaned dataset & customer risk report CSVs
├── models/                       # Serialized pipeline, metadata & evaluation JSON
├── reports/
│   ├── figures/                  # 9 publication-quality EDA & ML figures
│   ├── FinTech_Churn_Project_Report.docx
│   └── FinTech_Churn_Presentation.pptx
├── sql/
│   ├── schema.sql                # MySQL DDL for cleaned & predictions tables
│   └── analysis_queries.sql      # Business SQL queries
├── src/
│   ├── data_cleaning.py          # Validation, sentinels, IQR bounds & MICE imputer
│   ├── feature_engineering.py    # 14 FinTech domain features & ColumnTransformer
│   ├── eda_analysis.py           # Statistical tests & EDA chart generation
│   ├── modeling.py               # Leakage-free 64/16/20 split, CV tuning & OOF scoring
│   ├── evaluation.py             # Metrics, threshold sweeps, risk tiers & eval plots
│   ├── db_mysql.py               # MySQL loader with local SQLite persistence
│   ├── report_generator.py       # Word report & PPTX deck builder
│   └── pipeline.py               # End-to-end CLI orchestrator
├── tests/test_pipeline.py        # Pytest unit & Streamlit AppTest suite
├── streamlit_app.py              # Multipage Streamlit entrypoint
├── .env.example
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart

### 1. Environment Setup
```bash
cd fintech-churn-prediction
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run the End-to-End Pipeline
```bash
python -m src.pipeline
```

### 3. Configure & Load MySQL Database
Copy `.env.example` to `.env` and fill in your local MySQL credentials (`MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_USER`, `MYSQL_PASSWORD`, `MYSQL_DATABASE`), then run:
```bash
python -m src.db_mysql
```
When MySQL is not configured, `src/db_mysql.py` persists the same relational schema (`customers_cleaned` and `customer_churn_predictions`) to `data/processed/fintech_churn.db` (SQLite) so the SQL explorer and analytical queries run seamlessly.

### 4. Launch the Streamlit Application
```bash
streamlit run streamlit_app.py
```

### 5. Run Automated Tests
```bash
pytest -v
```
