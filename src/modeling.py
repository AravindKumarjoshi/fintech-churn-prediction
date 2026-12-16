"""Leakage-free ML model training, tuning, evaluation, and customer risk report export.

Models compared (all built on top of AdvancedDataCleaner + DomainFeatureEngineer):
1. Logistic Regression (Baseline + class_weight='balanced', StandardScaler + OneHotEncoder)
2. Logistic Regression + SMOTE (comparing oversampling vs class weighting)
3. Random Forest Classifier (tuned with StratifiedKFold CV)
4. Extra Trees Classifier (tuned with StratifiedKFold CV)
5. HistGradientBoostingClassifier (bonus modern gradient-boosted tree benchmark)

Split strategy (zero leakage):
- 80% Train-Validation / 20% Held-Out Test (stratified on churn_90d)
- Within Train-Validation: 80% Train (64k) / 20% Validation (16k) for model comparison &
  threshold optimization BEFORE final evaluation on Test (20k).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
from joblib import parallel_backend
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from config.settings import (
    EVALUATION_SUMMARY_PATH,
    FIGURES_DIR,
    ID_COL,
    MODEL_ARTIFACT_PATH,
    MODEL_METADATA_PATH,
    RANDOM_STATE,
    RISK_REPORT_PATH,
    TARGET_COL,
    TEST_SIZE,
    VAL_SIZE_WITHIN_TRAIN,
)
from src.data_cleaning import AdvancedDataCleaner, validate_and_flag_raw
from src.evaluation import (
    assign_risk_category,
    compute_classification_metrics,
    generate_evaluation_plots,
    recommend_retention_action,
    sweep_thresholds,
)
from src.feature_engineering import (
    DomainFeatureEngineer,
    build_feature_preprocessor,
)


def _extract_feature_importance(
    fitted_pipeline: Pipeline,
    X_eval_feat: pd.DataFrame | None = None,
    y_eval: pd.Series | None = None,
) -> pd.DataFrame:
    """Extract feature names and relative importances (or permutation importance)."""
    pre = fitted_pipeline.named_steps["preprocessor"]
    clf = fitted_pipeline.named_steps["classifier"]
    names = list(pre.get_feature_names_out())

    if hasattr(clf, "feature_importances_"):
        raw_imp = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        raw_imp = np.abs(np.asarray(clf.coef_[0], dtype=float))
    elif X_eval_feat is not None and y_eval is not None:
        X_trans = pre.transform(X_eval_feat)
        perm = permutation_importance(
            clf,
            X_trans,
            y_eval,
            scoring="average_precision",
            n_repeats=5,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
        raw_imp = np.clip(perm.importances_mean, a_min=0.0, a_max=None)
    else:
        raw_imp = np.zeros(len(names), dtype=float)

    total = raw_imp.sum()
    norm_imp = raw_imp / total if total > 0 else raw_imp
    fi_df = (
        pd.DataFrame({"feature": names, "importance": np.round(norm_imp, 6)})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    return fi_df


def train_and_evaluate_models(
    raw_df: pd.DataFrame,
    model_artifact_path: Path = MODEL_ARTIFACT_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
    eval_summary_path: Path = EVALUATION_SUMMARY_PATH,
    risk_report_path: Path = RISK_REPORT_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Train, tune, compare models, optimize threshold on validation, score test & export risk report."""
    # Step 1: Stateless raw validation & flagging
    validated_df, _ = validate_and_flag_raw(raw_df, drop_duplicates=True)
    feature_cols = [c for c in validated_df.columns if c not in (ID_COL, TARGET_COL)]

    X_all = validated_df[feature_cols].copy()
    y_all = validated_df[TARGET_COL].astype(int).copy()

    # Step 2: Stratified 80:20 Train-Val / Test split
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X_all,
        y_all,
        test_size=TEST_SIZE,
        stratify=y_all,
        random_state=RANDOM_STATE,
    )

    # Step 3: Stratified Train (64%) / Validation (16%) split for threshold selection
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=VAL_SIZE_WITHIN_TRAIN,
        stratify=y_train_val,
        random_state=RANDOM_STATE,
    )

    # Pre-fit data cleaner & feature matrix once on X_train for fast CV hyperparameter search
    # (Then wrap full end-to-end pipeline including AdvancedDataCleaner for deployment!)
    train_cleaner = AdvancedDataCleaner(winsor_quantile=0.995, random_state=RANDOM_STATE)
    X_train_clean = train_cleaner.fit_transform(X_train)
    X_val_clean = train_cleaner.transform(X_val)

    fe = DomainFeatureEngineer()
    X_train_feat = fe.transform(X_train_clean)
    X_val_feat = fe.transform(X_val_clean)

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    # Define candidate model pipelines (operating on cleaned + engineered features)
    candidates: dict[str, dict[str, Any]] = {}

    # 1. Logistic Regression (Baseline, balanced class weights)
    print("  Training Logistic Regression...", flush=True)
    lr_pipe = Pipeline(
        steps=[
            ("preprocessor", build_feature_preprocessor(scale_numeric=True)),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    lr_search = RandomizedSearchCV(
        lr_pipe,
        param_distributions={"classifier__alpha": [0.5, 1.0, 2.0, 5.0, 20.0]},
        n_iter=5,
        scoring="average_precision",
        cv=cv,
        n_jobs=1,
        random_state=RANDOM_STATE,
    )
    lr_search.fit(X_train_feat, y_train)
    candidates["Logistic Regression"] = {
        "estimator": lr_search.best_estimator_,
        "best_params": lr_search.best_params_,
        "cv_pr_auc": round(float(lr_search.best_score_), 4),
    }

    # 2. Logistic Regression + SMOTE (Class imbalance oversampling comparison)
    print("  Training Logistic Regression (SMOTE)...", flush=True)
    lr_smote_pipe = ImbPipeline(
        steps=[
            ("preprocessor", build_feature_preprocessor(scale_numeric=True)),
            ("smote", SMOTE(sampling_strategy=0.35, random_state=RANDOM_STATE)),
            (
                "classifier",
                LogisticRegression(
                    alpha=float(lr_search.best_params_.get("classifier__alpha", 1.0)),
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    lr_smote_pipe.fit(X_train_feat, y_train)
    candidates["Logistic Regression (SMOTE)"] = {
        "estimator": lr_smote_pipe,
        "best_params": {"smote__sampling_strategy": 0.35, **lr_search.best_params_},
        "cv_pr_auc": None,
    }

    with parallel_backend("threading", n_jobs=4):
        # 3. Random Forest Classifier (Tuned)
        print("  Training Random Forest...", flush=True)
        rf_pipe = Pipeline(
            steps=[
                ("preprocessor", build_feature_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=120,
                        class_weight="balanced_subsample",
                        random_state=RANDOM_STATE,
                        n_jobs=4,
                    ),
                ),
            ]
        )
        rf_search = RandomizedSearchCV(
            rf_pipe,
            param_distributions={
                "classifier__max_depth": [8, 10, 12],
                "classifier__min_samples_leaf": [15, 25, 40],
                "classifier__max_features": ["sqrt", 0.35],
            },
            n_iter=5,
            scoring="average_precision",
            cv=cv,
            n_jobs=1,
            random_state=RANDOM_STATE,
        )
        rf_search.fit(X_train_feat, y_train)
        candidates["Random Forest"] = {
            "estimator": rf_search.best_estimator_,
            "best_params": rf_search.best_params_,
            "cv_pr_auc": round(float(rf_search.best_score_), 4),
        }

        # 4. Extra Trees Classifier (Tuned)
        print("  Training Extra Trees...", flush=True)
        et_pipe = Pipeline(
            steps=[
                ("preprocessor", build_feature_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    ExtraTreesClassifier(
                        n_estimators=120,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=4,
                    ),
                ),
            ]
        )
        et_search = RandomizedSearchCV(
            et_pipe,
            param_distributions={
                "classifier__max_depth": [10, 12, 15],
                "classifier__min_samples_leaf": [15, 25, 40],
                "classifier__max_features": ["sqrt", 0.4],
            },
            n_iter=5,
            scoring="average_precision",
            cv=cv,
            n_jobs=1,
            random_state=RANDOM_STATE,
        )
        et_search.fit(X_train_feat, y_train)
        candidates["Extra Trees"] = {
            "estimator": et_search.best_estimator_,
            "best_params": et_search.best_params_,
            "cv_pr_auc": round(float(et_search.best_score_), 4),
        }

    # 5. HistGradientBoostingClassifier (Tuned)
    print("  Training HistGradientBoosting...", flush=True)
    hgb_pipe = Pipeline(
        steps=[
            ("preprocessor", build_feature_preprocessor(scale_numeric=False)),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    hgb_search = RandomizedSearchCV(
        hgb_pipe,
        param_distributions={
            "classifier__max_iter": [120, 180],
            "classifier__max_depth": [4, 6, 8],
            "classifier__learning_rate": [0.04, 0.06, 0.1],
            "classifier__min_samples_leaf": [25, 50],
        },
        n_iter=6,
        scoring="average_precision",
        cv=cv,
        n_jobs=1,
        random_state=RANDOM_STATE,
    )
    hgb_search.fit(X_train_feat, y_train)
    candidates["HistGradientBoosting"] = {
        "estimator": hgb_search.best_estimator_,
        "best_params": hgb_search.best_params_,
        "cv_pr_auc": round(float(hgb_search.best_score_), 4),
    }

    # Step 4: Compare all models on Validation set & select winner by Validation PR-AUC
    validation_results: dict[str, Any] = {}
    val_probs_by_model: dict[str, np.ndarray] = {}
    for mname, info in candidates.items():
        est = info["estimator"]
        v_prob = est.predict_proba(X_val_feat)[:, 1]
        val_probs_by_model[mname] = v_prob
        metrics_05 = compute_classification_metrics(y_val, v_prob, threshold=0.50)
        sweep_df, f1_best, biz_best = sweep_thresholds(y_val, v_prob)
        validation_results[mname] = {
            "best_params": info["best_params"],
            "cv_pr_auc": info["cv_pr_auc"],
            "metrics_at_0_50": metrics_05,
            "f1_optimal_threshold": round(float(f1_best["threshold"]), 2),
            "f1_optimal_score": round(float(f1_best["f1_score"]), 4),
            "business_optimal_threshold": round(float(biz_best["threshold"]), 2),
            "business_net_value_inr": round(float(biz_best["net_business_value_inr"]), 2),
            "metrics_at_business_threshold": compute_classification_metrics(
                y_val, v_prob, threshold=float(biz_best["threshold"])
            ),
        }

    # Select winning model strictly from validation PR-AUC (primary metric for 5% churn)
    best_model_name = max(
        validation_results.keys(),
        key=lambda k: validation_results[k]["metrics_at_0_50"]["pr_auc"],
    )
    best_val_probs = val_probs_by_model[best_model_name]
    val_sweep_df, f1_best_val, biz_best_val = sweep_thresholds(y_val, best_val_probs)

    selected_threshold = float(biz_best_val["threshold"])
    f1_threshold = float(f1_best_val["threshold"])
    medium_threshold = round(selected_threshold * 0.50, 2)

    # Step 5: Refit all models as FULL end-to-end pipelines (Cleaner -> FE -> Classifier) on Train-Val (80%)
    # and evaluate honestly on Held-Out Test (20%) using locked validation thresholds!
    full_pipelines: dict[str, Pipeline | ImbPipeline] = {}
    test_results: dict[str, Any] = {}
    test_probs_by_model: dict[str, np.ndarray] = {}

    # Fit cleaner once on X_train_val so shared test transformations stay fast while remaining strictly zero-leakage
    tv_cleaner = AdvancedDataCleaner(winsor_quantile=0.995, random_state=RANDOM_STATE)
    X_tv_clean = tv_cleaner.fit_transform(X_train_val)
    X_test_clean = tv_cleaner.transform(X_test)
    X_tv_feat = fe.transform(X_tv_clean)
    X_test_feat = fe.transform(X_test_clean)

    with parallel_backend("threading", n_jobs=4):
        for mname, info in candidates.items():
            print(f"  Refitting final {mname} on 80% Train-Val...", flush=True)
            model_core = clone(info["estimator"])
            # Increase forest trees slightly on final refit while keeping artifact compact
            clf_step = model_core.named_steps["classifier"]
            if hasattr(clf_step, "n_estimators"):
                clf_step.set_params(n_estimators=180)
            model_core.fit(X_tv_feat, y_train_val)

            # Wrap complete deployable pipeline (accepts raw validated/single-row DataFrame)
            end_to_end = Pipeline(
                steps=[
                    ("cleaner", tv_cleaner),
                    ("feature_engineer", fe),
                    ("preprocessor", model_core.named_steps["preprocessor"]),
                    ("classifier", model_core.named_steps["classifier"]),
                ]
            )
            full_pipelines[mname] = end_to_end

            t_prob = model_core.predict_proba(X_test_feat)[:, 1]
            test_probs_by_model[mname] = t_prob
            m_thresh = float(validation_results[mname]["business_optimal_threshold"])
            test_results[mname] = {
                "metrics_at_0_50": compute_classification_metrics(y_test, t_prob, threshold=0.50),
                "metrics_at_val_business_threshold": compute_classification_metrics(
                    y_test, t_prob, threshold=m_thresh
                ),
                "metrics_at_val_f1_threshold": compute_classification_metrics(
                    y_test,
                    t_prob,
                    threshold=float(validation_results[mname]["f1_optimal_threshold"]),
                ),
            }

    best_pipeline = full_pipelines[best_model_name]
    model_artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_artifact_path, compress=3)

    # Feature importance from winning pipeline
    print("  Computing feature importance & 5-fold OOF risk report...", flush=True)
    fi_df = _extract_feature_importance(best_pipeline, X_eval_feat=X_test_feat, y_eval=y_test)

    # Step 6: Out-of-sample risk scoring across all 100,000 customers
    # Train-Val gets 5-fold OOF probabilities (strictly out-of-sample!); Test gets Test predictions.
    best_core_for_oof = clone(candidates[best_model_name]["estimator"])
    clf_oof = best_core_for_oof.named_steps["classifier"]
    if hasattr(clf_oof, "n_estimators"):
        clf_oof.set_params(n_estimators=180)
    with parallel_backend("threading", n_jobs=4):
        oof_probs_tv = cross_val_predict(
            best_core_for_oof,
            X_tv_feat,
            y_train_val,
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
            method="predict_proba",
            n_jobs=1,
        )[:, 1]

    all_probs = pd.Series(index=validated_df.index, dtype=float)
    all_splits = pd.Series(index=validated_df.index, dtype=str)
    all_probs.loc[X_train_val.index] = oof_probs_tv
    all_splits.loc[X_train_val.index] = "train_val_oof"
    all_probs.loc[X_test.index] = test_probs_by_model[best_model_name]
    all_splits.loc[X_test.index] = "test_holdout"

    # Build customer-level risk report
    cleaned_all = pd.concat([X_tv_clean, X_test_clean]).sort_index()
    risk_df = pd.DataFrame(
        {
            "customer_id": validated_df[ID_COL],
            "dataset_split": all_splits,
            "region": cleaned_all["region"],
            "app_plan": cleaned_all["app_plan"],
            "risk_segment": cleaned_all["risk_segment"],
            "average_balance_inr": cleaned_all["average_balance_inr"],
            "failed_payments_6m": cleaned_all["failed_payments_6m"],
            "support_tickets_6m": cleaned_all["support_tickets_6m"],
            "days_since_last_login": cleaned_all["days_since_last_login"],
            "auto_save_enabled": cleaned_all["auto_save_enabled"],
            "account_tenure_months": cleaned_all["account_tenure_months"],
            "churn_probability": np.round(all_probs.values, 4),
            "predicted_churn": (all_probs.values >= selected_threshold).astype(int),
            "actual_churn_90d": y_all.values,
        }
    )
    risk_df["risk_category"] = risk_df["churn_probability"].apply(
        lambda p: assign_risk_category(p, high_threshold=selected_threshold, medium_threshold=medium_threshold)
    )
    risk_df["recommended_action"] = [
        recommend_retention_action(row, row["risk_category"])
        for row in risk_df.to_dict(orient="records")
    ]
    risk_df["model_name"] = best_model_name
    risk_df["decision_threshold"] = selected_threshold

    risk_report_path.parent.mkdir(parents=True, exist_ok=True)
    risk_df.to_csv(risk_report_path, index=False)

    # Generate Evaluation Charts
    eval_figs = generate_evaluation_plots(
        y_test=y_test,
        test_probs_by_model=test_probs_by_model,
        best_model_name=best_model_name,
        val_sweep_df=val_sweep_df,
        selected_threshold=selected_threshold,
        f1_threshold=f1_threshold,
        risk_report_df=risk_df,
        feature_importance_df=fi_df,
        figures_dir=figures_dir,
    )

    risk_tier_summary = (
        risk_df.groupby("risk_category")
        .agg(
            customers=("customer_id", "count"),
            actual_churns=("actual_churn_90d", "sum"),
            observed_churn_rate_pct=("actual_churn_90d", lambda s: round(float(s.mean() * 100.0), 2)),
            avg_predicted_prob=("churn_probability", lambda s: round(float(s.mean()), 4)),
            avg_balance_inr=("average_balance_inr", lambda s: round(float(s.mean()), 2)),
        )
        .to_dict(orient="index")
    )

    # Save metadata & evaluation summary JSONs
    metadata = {
        "best_model_name": best_model_name,
        "selected_threshold": selected_threshold,
        "f1_optimal_threshold": f1_threshold,
        "medium_risk_threshold": medium_threshold,
        "high_risk_threshold": selected_threshold,
        "train_rows": int(len(X_train)),
        "validation_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
        "feature_importance_top20": fi_df.head(20).to_dict(orient="records"),
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    eval_summary = {
        "best_model_name": best_model_name,
        "selected_threshold": selected_threshold,
        "f1_optimal_threshold": f1_threshold,
        "medium_risk_threshold": medium_threshold,
        "validation_comparison": validation_results,
        "test_comparison": test_results,
        "validation_threshold_sweep": val_sweep_df.round(4).to_dict(orient="records"),
        "risk_tier_summary": risk_tier_summary,
        "top_features": fi_df.head(15).to_dict(orient="records"),
        "evaluation_figures": [str(p) for p in eval_figs],
    }
    eval_summary_path.parent.mkdir(parents=True, exist_ok=True)
    eval_summary_path.write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")

    return eval_summary
