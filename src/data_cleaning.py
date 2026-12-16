"""Data validation, sentinel cleanup, IQR outlier analysis, and advanced imputation.

Implements leakage-free sklearn-compatible preprocessing:
1. Stateless domain validation & missingness/anomaly flagging.
2. Classifier-based imputation for missing ``app_plan`` (exploiting spend/transaction signal).
3. Explicit ``"Undisclosed"`` preservation for ``employment_type`` MNAR signal.
4. Multivariate Imputation by Chained Equations (MICE / ``IterativeImputer``) in log-space
   for numeric nulls and converted sentinel values.
5. IQR outlier auditing and extreme-tail Winsorization fitted strictly on training data.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.metrics import accuracy_score, mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

from config.settings import (
    ID_COL,
    MAX_VALID_LOGIN_DAYS,
    RANDOM_STATE,
    TARGET_COL,
    VALID_AGE_MAX,
    VALID_AGE_MIN,
)

MICE_NUMERIC_COLS = [
    "age",
    "annual_income_inr",
    "account_tenure_months",
    "monthly_transactions",
    "monthly_spend_inr",
    "average_balance_inr",
    "failed_payments_6m",
    "support_tickets_6m",
    "days_since_last_login",
    "has_savings_goal",
    "auto_save_enabled",
]

LOG_TRANSFORM_COLS = [
    "annual_income_inr",
    "monthly_spend_inr",
    "average_balance_inr",
]

OUTLIER_AUDIT_COLS = [
    "age",
    "annual_income_inr",
    "account_tenure_months",
    "monthly_transactions",
    "monthly_spend_inr",
    "average_balance_inr",
    "failed_payments_6m",
    "support_tickets_6m",
    "days_since_last_login",
]

WINSORIZE_COLS = [
    "annual_income_inr",
    "monthly_spend_inr",
    "average_balance_inr",
]

APP_PLAN_PREDICTORS = [
    "age",
    "annual_income_inr",
    "account_tenure_months",
    "monthly_transactions",
    "monthly_spend_inr",
    "average_balance_inr",
    "failed_payments_6m",
    "support_tickets_6m",
    "days_since_last_login",
    "has_savings_goal",
    "auto_save_enabled",
    "region",
    "risk_segment",
]


@dataclass
class DataAuditReport:
    raw_rows: int
    raw_cols: int
    exact_duplicates_removed: int
    duplicate_ids_removed: int
    invalid_age_count: int
    login_sentinel_count: int
    spend_without_txn_count: int
    missing_counts: dict[str, int]
    iqr_outlier_summary: dict[str, dict[str, float | int]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_iqr_summary(df: pd.DataFrame, cols: list[str] | None = None) -> dict[str, dict[str, float | int]]:
    """Compute 1.5*IQR bounds and outlier counts per numeric feature."""
    target_cols = cols or OUTLIER_AUDIT_COLS
    summary: dict[str, dict[str, float | int]] = {}
    for col in target_cols:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        extreme_upper = q3 + 3.0 * iqr
        n_below = int((series < lower).sum())
        n_above = int((series > upper).sum())
        n_extreme_above = int((series > extreme_upper).sum())
        summary[col] = {
            "q1": round(q1, 2),
            "q3": round(q3, 2),
            "iqr": round(iqr, 2),
            "lower_bound_1_5": round(lower, 2),
            "upper_bound_1_5": round(upper, 2),
            "upper_bound_3_0": round(extreme_upper, 2),
            "outliers_below": n_below,
            "outliers_above": n_above,
            "total_iqr_outliers": n_below + n_above,
            "outlier_pct": round((n_below + n_above) / len(series) * 100.0, 2),
            "extreme_outliers_above_3iqr": n_extreme_above,
        }
    return summary


def validate_and_flag_raw(
    df: pd.DataFrame,
    drop_duplicates: bool = True,
) -> tuple[pd.DataFrame, DataAuditReport]:
    """Apply stateless cleaning, type coercion, sentinel flagging, and missing indicators.

    Important: Does not compute dataset-wide statistics so it introduces zero data leakage.
    """
    cleaned = df.copy()
    raw_rows, raw_cols = cleaned.shape

    # Normalize categorical strings
    for col in ["customer_id", "region", "employment_type", "app_plan", "risk_segment"]:
        if col in cleaned.columns:
            mask = cleaned[col].notna()
            cleaned.loc[mask, col] = cleaned.loc[mask, col].astype(str).str.strip()
            cleaned.loc[cleaned[col].isin(["", "nan", "None", "NULL", "null"]), col] = np.nan

    # Enforce numeric dtypes cleanly
    numeric_coerce = [
        "age",
        "annual_income_inr",
        "account_tenure_months",
        "monthly_transactions",
        "monthly_spend_inr",
        "average_balance_inr",
        "failed_payments_6m",
        "support_tickets_6m",
        "days_since_last_login",
        "has_savings_goal",
        "auto_save_enabled",
    ]
    for col in numeric_coerce:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    exact_dups = int(cleaned.duplicated().sum())
    id_dups = int(cleaned[ID_COL].duplicated().sum()) if ID_COL in cleaned.columns else 0
    if drop_duplicates:
        cleaned = cleaned.drop_duplicates()
        if ID_COL in cleaned.columns:
            cleaned = cleaned.drop_duplicates(subset=[ID_COL], keep="first")
        cleaned = cleaned.reset_index(drop=True)

    # Audit IQR before modifying sentinels
    iqr_summary = compute_iqr_summary(cleaned)

    # Raw missing counts (before converting sentinels to NaN)
    missing_counts = {
        col: int(cleaned[col].isna().sum())
        for col in cleaned.columns
        if col not in (ID_COL, TARGET_COL)
    }

    # Missingness indicator flags (preserve informative missingness such as employment_type)
    cleaned["employment_missing_flag"] = cleaned["employment_type"].isna().astype(int)
    cleaned["app_plan_missing_flag"] = cleaned["app_plan"].isna().astype(int)
    cleaned["income_missing_flag"] = cleaned["annual_income_inr"].isna().astype(int)
    cleaned["balance_missing_flag"] = cleaned["average_balance_inr"].isna().astype(int)
    cleaned["spend_missing_flag"] = cleaned["monthly_spend_inr"].isna().astype(int)
    cleaned["failed_payments_missing_flag"] = cleaned["failed_payments_6m"].isna().astype(int)
    cleaned["login_missing_flag"] = cleaned["days_since_last_login"].isna().astype(int)
    cleaned["total_missing_cols"] = (
        cleaned["employment_missing_flag"]
        + cleaned["app_plan_missing_flag"]
        + cleaned["income_missing_flag"]
        + cleaned["balance_missing_flag"]
        + cleaned["spend_missing_flag"]
        + cleaned["failed_payments_missing_flag"]
        + cleaned["login_missing_flag"]
    )

    # Sentinel & invalid value detection
    invalid_age_mask = (cleaned["age"] < VALID_AGE_MIN) | (cleaned["age"] > VALID_AGE_MAX)
    invalid_age_count = int(invalid_age_mask.fillna(False).sum())
    cleaned["age_invalid_flag"] = invalid_age_mask.fillna(False).astype(int)
    cleaned.loc[invalid_age_mask, "age"] = np.nan

    login_sentinel_mask = cleaned["days_since_last_login"] > MAX_VALID_LOGIN_DAYS
    login_sentinel_count = int(login_sentinel_mask.fillna(False).sum())
    cleaned["login_sentinel_flag"] = login_sentinel_mask.fillna(False).astype(int)
    cleaned.loc[login_sentinel_mask, "days_since_last_login"] = np.nan

    # Negative value protection on non-negative financial/count columns
    for col in [
        "annual_income_inr",
        "account_tenure_months",
        "monthly_transactions",
        "monthly_spend_inr",
        "average_balance_inr",
        "failed_payments_6m",
        "support_tickets_6m",
        "days_since_last_login",
    ]:
        if col in cleaned.columns:
            cleaned.loc[cleaned[col] < 0, col] = np.nan

    # Logical cross-field flag
    spend_without_txn = (cleaned["monthly_transactions"] == 0) & (cleaned["monthly_spend_inr"] > 0)
    spend_without_txn_count = int(spend_without_txn.fillna(False).sum())
    cleaned["spend_without_txn_flag"] = spend_without_txn.fillna(False).astype(int)

    audit = DataAuditReport(
        raw_rows=raw_rows,
        raw_cols=raw_cols,
        exact_duplicates_removed=exact_dups,
        duplicate_ids_removed=id_dups,
        invalid_age_count=invalid_age_count,
        login_sentinel_count=login_sentinel_count,
        spend_without_txn_count=spend_without_txn_count,
        missing_counts=missing_counts,
        iqr_outlier_summary=iqr_summary,
    )
    return cleaned, audit


class AdvancedDataCleaner(BaseEstimator, TransformerMixin):
    """Leakage-free advanced imputer & extreme-outlier Winsorizer.

    Never reads the target column ``churn_90d``.

    Parameters
    ----------
    winsor_quantile : float
        Upper percentile cap for extreme right-skewed monetary columns
        (applied gently at 0.995 so true high-net-worth spread remains while
        injected 50x-100x spikes do not distort linear models or MICE).
    random_state : int
        Random seed for reproducible imputation models.
    """

    def __init__(self, winsor_quantile: float = 0.995, random_state: int = RANDOM_STATE) -> None:
        self.winsor_quantile = winsor_quantile
        self.random_state = random_state

    def _prepare_app_plan_features(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        work = df[APP_PLAN_PREDICTORS].copy()
        num_cols = [c for c in APP_PLAN_PREDICTORS if c not in ("region", "risk_segment")]
        cat_cols = ["region", "risk_segment"]

        if fit:
            self._app_cat_encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1
            )
            cat_arr = self._app_cat_encoder.fit_transform(work[cat_cols].fillna("Unknown"))
        else:
            cat_arr = self._app_cat_encoder.transform(work[cat_cols].fillna("Unknown"))

        num_arr = work[num_cols].to_numpy(dtype=float)
        return np.hstack([num_arr, cat_arr])

    def _prepare_mice_matrix(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        work = df[MICE_NUMERIC_COLS].copy()
        for col in LOG_TRANSFORM_COLS:
            work[col] = np.log1p(np.clip(work[col], a_min=0.0, a_max=None))

        app_map = {"Basic": 0.0, "Plus": 1.0, "Premium": 2.0}
        risk_map = {"Low": 0.0, "Medium": 1.0, "High": 2.0}
        app_ord = df["app_plan"].map(app_map).fillna(-1.0).to_numpy(dtype=float).reshape(-1, 1)
        risk_ord = df["risk_segment"].map(risk_map).fillna(1.0).to_numpy(dtype=float).reshape(-1, 1)

        region_df = df[["region"]].fillna("Unknown")
        if fit:
            self._mice_region_encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1
            )
            region_arr = self._mice_region_encoder.fit_transform(region_df)
        else:
            region_arr = self._mice_region_encoder.transform(region_df)

        return np.hstack([work.to_numpy(dtype=float), app_ord, risk_ord, region_arr])

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AdvancedDataCleaner":
        df = X.copy()

        # 1. Fit outlier Winsorization bounds (lower 0.1%, upper winsor_quantile)
        self.winsor_bounds_: dict[str, tuple[float, float]] = {}
        for col in WINSORIZE_COLS:
            s = df[col].dropna()
            low = float(s.quantile(0.001))
            high = float(s.quantile(self.winsor_quantile))
            self.winsor_bounds_[col] = (low, high)
            df[col] = df[col].clip(lower=low, upper=high)

        # 2. Fit classifier imputer for app_plan on observed rows
        obs_mask = df["app_plan"].notna()
        self.app_plan_mode_ = str(df.loc[obs_mask, "app_plan"].mode().iloc[0])
        X_app = self._prepare_app_plan_features(df.loc[obs_mask], fit=True)
        y_app = df.loc[obs_mask, "app_plan"].astype(str)
        self.app_plan_clf_ = HistGradientBoostingClassifier(
            max_iter=80,
            max_depth=6,
            learning_rate=0.08,
            random_state=self.random_state,
        )
        self.app_plan_clf_.fit(X_app, y_app)

        # Predict missing app_plan on training df before fitting MICE so MICE sees full app_plan context
        miss_app_mask = df["app_plan"].isna()
        if miss_app_mask.any():
            X_miss_app = self._prepare_app_plan_features(df.loc[miss_app_mask], fit=False)
            df.loc[miss_app_mask, "app_plan"] = self.app_plan_clf_.predict(X_miss_app)

        # 3. Handle employment_type missingness via explicit category (preserves MNAR lower churn)
        df["employment_type"] = df["employment_type"].fillna("Undisclosed")
        df["region"] = df["region"].fillna(str(df["region"].mode().iloc[0]))
        df["risk_segment"] = df["risk_segment"].fillna(str(df["risk_segment"].mode().iloc[0]))
        self.region_mode_ = str(df["region"].mode().iloc[0])
        self.risk_mode_ = str(df["risk_segment"].mode().iloc[0])

        # 4. Fit MICE IterativeImputer in log-space for monetary columns + behavioral covariates
        mice_mat = self._prepare_mice_matrix(df, fit=True)
        self.mice_imputer_ = IterativeImputer(
            max_iter=15,
            tol=1e-3,
            sample_posterior=False,
            initial_strategy="median",
            random_state=self.random_state,
        )
        self.mice_imputer_.fit(mice_mat)

        # Learn domain lower/upper clipping bounds from training data
        self.numeric_bounds_: dict[str, tuple[float, float]] = {
            "age": (float(VALID_AGE_MIN), float(VALID_AGE_MAX)),
            "annual_income_inr": (float(df["annual_income_inr"].min()), self.winsor_bounds_["annual_income_inr"][1]),
            "account_tenure_months": (1.0, 120.0),
            "monthly_transactions": (0.0, float(df["monthly_transactions"].max())),
            "monthly_spend_inr": (float(df["monthly_spend_inr"].min()), self.winsor_bounds_["monthly_spend_inr"][1]),
            "average_balance_inr": (float(df["average_balance_inr"].min()), self.winsor_bounds_["average_balance_inr"][1]),
            "failed_payments_6m": (0.0, float(df["failed_payments_6m"].max())),
            "support_tickets_6m": (0.0, float(df["support_tickets_6m"].max())),
            "days_since_last_login": (0.0, float(MAX_VALID_LOGIN_DAYS)),
            "has_savings_goal": (0.0, 1.0),
            "auto_save_enabled": (0.0, 1.0),
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # 1. Winsorize extreme financial spikes using training thresholds
        for col, (low, high) in self.winsor_bounds_.items():
            if col in df.columns:
                df[col] = df[col].clip(lower=low, upper=high)

        # 2. Fill categoricals
        df["employment_type"] = df["employment_type"].fillna("Undisclosed")
        df["region"] = df["region"].fillna(self.region_mode_)
        df["risk_segment"] = df["risk_segment"].fillna(self.risk_mode_)

        miss_app_mask = df["app_plan"].isna()
        if miss_app_mask.any():
            X_miss_app = self._prepare_app_plan_features(df.loc[miss_app_mask], fit=False)
            df.loc[miss_app_mask, "app_plan"] = self.app_plan_clf_.predict(X_miss_app)

        # 3. Apply MICE imputation in log-space
        mice_mat = self._prepare_mice_matrix(df, fit=False)
        imputed_mat = self.mice_imputer_.transform(mice_mat)[:, : len(MICE_NUMERIC_COLS)]
        imputed_df = pd.DataFrame(imputed_mat, columns=MICE_NUMERIC_COLS, index=df.index)

        for col in LOG_TRANSFORM_COLS:
            imputed_df[col] = np.expm1(np.clip(imputed_df[col], a_min=0.0, a_max=20.0))

        # Fill ONLY originally missing cells so observed non-missing values remain exact
        for col in MICE_NUMERIC_COLS:
            miss_mask = df[col].isna()
            if miss_mask.any():
                low, high = self.numeric_bounds_[col]
                vals = imputed_df.loc[miss_mask, col].clip(lower=low, upper=high)
                if col in (
                    "age",
                    "account_tenure_months",
                    "monthly_transactions",
                    "failed_payments_6m",
                    "support_tickets_6m",
                    "days_since_last_login",
                    "has_savings_goal",
                    "auto_save_enabled",
                ):
                    vals = vals.round()
                df.loc[miss_mask, col] = vals

        # Cast integer count columns cleanly
        for col in [
            "age",
            "account_tenure_months",
            "monthly_transactions",
            "failed_payments_6m",
            "support_tickets_6m",
            "days_since_last_login",
            "has_savings_goal",
            "auto_save_enabled",
        ]:
            df[col] = df[col].round().astype(int)

        for col in ["annual_income_inr", "monthly_spend_inr", "average_balance_inr"]:
            df[col] = df[col].round(2)

        return df


def benchmark_imputation_methods(
    raw_df: pd.DataFrame,
    sample_size: int = 25000,
    mask_fraction: float = 0.15,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Quantitatively compare Simple Median/Mode vs Advanced MICE + Classifier Imputation.

    Masks known observed values on a holdout sample and measures RMSE/MAE/Accuracy.
    """
    validated, _ = validate_and_flag_raw(raw_df, drop_duplicates=True)
    complete = validated.dropna(
        subset=[
            "age",
            "annual_income_inr",
            "monthly_spend_inr",
            "average_balance_inr",
            "failed_payments_6m",
            "days_since_last_login",
            "app_plan",
        ]
    ).copy()

    if len(complete) > sample_size:
        complete = complete.sample(n=sample_size, random_state=random_state).reset_index(drop=True)

    train_df, test_df = train_test_split(complete, test_size=0.30, random_state=random_state)
    rng = np.random.default_rng(random_state)

    eval_num_cols = [
        "annual_income_inr",
        "monthly_spend_inr",
        "average_balance_inr",
        "failed_payments_6m",
        "days_since_last_login",
    ]

    masked_test = test_df.copy()
    masks: dict[str, np.ndarray] = {}
    for col in [*eval_num_cols, "app_plan"]:
        mask = rng.random(len(masked_test)) < mask_fraction
        masks[col] = mask
        masked_test.loc[mask, col] = np.nan

    # Baseline: Simple Median + Mode
    simple_num = SimpleImputer(strategy="median").fit(train_df[eval_num_cols])
    simple_pred_num = pd.DataFrame(
        simple_num.transform(masked_test[eval_num_cols]),
        columns=eval_num_cols,
        index=masked_test.index,
    )
    mode_app = str(train_df["app_plan"].mode().iloc[0])
    simple_pred_app = masked_test["app_plan"].fillna(mode_app)

    # Advanced: MICE + Classifier Imputer
    adv_cleaner = AdvancedDataCleaner(winsor_quantile=0.995, random_state=random_state)
    adv_cleaner.fit(train_df)
    adv_pred = adv_cleaner.transform(masked_test)

    results: dict[str, Any] = {"numeric": {}, "categorical": {}}
    for col in eval_num_cols:
        mask = masks[col]
        # Evaluate against winsorized ground truth so 99.5% tail caps don't skew RMSE unfairly
        low, high = adv_cleaner.winsor_bounds_.get(col, (-np.inf, np.inf))
        y_true = test_df.loc[mask, col].clip(lower=low, upper=high)
        y_simple = simple_pred_num.loc[mask, col]
        y_adv = adv_pred.loc[mask, col]

        rmse_simple = float(root_mean_squared_error(y_true, y_simple))
        rmse_adv = float(root_mean_squared_error(y_true, y_adv))
        mae_simple = float(mean_absolute_error(y_true, y_simple))
        mae_adv = float(mean_absolute_error(y_true, y_adv))

        results["numeric"][col] = {
            "masked_count": int(mask.sum()),
            "median_rmse": round(rmse_simple, 2),
            "mice_rmse": round(rmse_adv, 2),
            "rmse_improvement_pct": round((rmse_simple - rmse_adv) / max(rmse_simple, 1e-9) * 100.0, 2),
            "median_mae": round(mae_simple, 2),
            "mice_mae": round(mae_adv, 2),
            "mae_improvement_pct": round((mae_simple - mae_adv) / max(mae_simple, 1e-9) * 100.0, 2),
        }

    app_mask = masks["app_plan"]
    acc_mode = float(accuracy_score(test_df.loc[app_mask, "app_plan"], simple_pred_app.loc[app_mask]))
    acc_clf = float(accuracy_score(test_df.loc[app_mask, "app_plan"], adv_pred.loc[app_mask, "app_plan"]))
    results["categorical"]["app_plan"] = {
        "masked_count": int(app_mask.sum()),
        "mode_accuracy": round(acc_mode, 4),
        "classifier_accuracy": round(acc_clf, 4),
        "accuracy_gain_pp": round((acc_clf - acc_mode) * 100.0, 2),
    }
    return results
