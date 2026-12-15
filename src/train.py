"""Model training, SMOTE balancing, GridSearchCV tuning, and benchmarking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.data import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COL, generate_churn_dataset

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def evaluate_model(model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_test, y_pred).tolist()
    return {
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "f1": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        "confusion_matrix": cm,
    }


def extract_feature_importances(best_pipeline: ImbPipeline) -> list[dict[str, float]]:
    preprocessor: ColumnTransformer = best_pipeline.named_steps["prep"]
    clf: XGBClassifier = best_pipeline.named_steps["clf"]
    feature_names = preprocessor.get_feature_names_out()
    importances = clf.feature_importances_
    ranked = sorted(
        (
            {"feature": str(name).replace("num__", "").replace("cat__", ""), "importance": round(float(imp), 4)}
            for name, imp in zip(feature_names, importances)
        ),
        key=lambda x: x["importance"],
        reverse=True,
    )
    return ranked


def train_and_benchmark(
    df: pd.DataFrame | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
    quick: bool = False,
) -> dict[str, Any]:
    """Train baseline models and tuned XGBoost+SMOTE pipeline; persist best model & metrics."""
    if df is None:
        df = generate_churn_dataset()

    X = df[ALL_FEATURES]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    baselines: dict[str, Pipeline] = {
        "Logistic Regression (Baseline)": Pipeline(
            [
                ("prep", build_preprocessor()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("prep", build_preprocessor()),
                ("clf", RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)),
            ]
        ),
        "XGBoost (No SMOTE)": Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=150,
                        max_depth=4,
                        learning_rate=0.08,
                        eval_metric="logloss",
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    results: dict[str, Any] = {}
    for name, pipe in baselines.items():
        pipe.fit(X_train, y_train)
        results[name] = evaluate_model(pipe, X_test, y_test)

    smote_xgb = ImbPipeline(
        [
            ("prep", build_preprocessor()),
            ("smote", SMOTE(random_state=42)),
            ("clf", XGBClassifier(eval_metric="logloss", random_state=42)),
        ]
    )

    param_grid = (
        {
            "clf__n_estimators": [120],
            "clf__max_depth": [3, 4],
            "clf__learning_rate": [0.06],
        }
        if quick
        else {
            "clf__n_estimators": [120, 200],
            "clf__max_depth": [3, 4, 5],
            "clf__learning_rate": [0.05, 0.1],
            "clf__subsample": [0.85, 1.0],
        }
    )

    cv = StratifiedKFold(n_splits=3 if quick else 5, shuffle=True, random_state=42)
    grid = GridSearchCV(
        smote_xgb,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    grid.fit(X_train, y_train)
    best_model: ImbPipeline = grid.best_estimator_

    results["XGBoost + SMOTE (GridSearchCV)"] = evaluate_model(best_model, X_test, y_test)

    baseline_xgb_recall = results["XGBoost (No SMOTE)"]["recall"]
    tuned_recall = results["XGBoost + SMOTE (GridSearchCV)"]["recall"]

    summary = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_churn_rate": round(float(y.mean()), 4),
        "best_params": {k.replace("clf__", ""): v for k, v in grid.best_params_.items()},
        "best_cv_roc_auc": round(float(grid.best_score_), 4),
        "recall_gain_over_baseline_xgb": round(float(tuned_recall - baseline_xgb_recall), 4),
        "models": results,
        "top_features": extract_feature_importances(best_model)[:10],
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, artifacts_dir / "best_churn_model.joblib")
    (artifacts_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    metrics = train_and_benchmark()
    print(json.dumps(metrics, indent=2))
