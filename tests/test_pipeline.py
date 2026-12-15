"""Unit tests for churn scoring pipeline and structured LLM explainer."""

from __future__ import annotations

from pathlib import Path

from src.data import ALL_FEATURES, TARGET_COL, generate_churn_dataset
from src.explainer import ChurnExplanation, explain_churn_prediction
from src.train import train_and_benchmark


def test_dataset_schema_and_imbalance():
    df = generate_churn_dataset(n_samples=1000, seed=7)
    assert len(df) == 1000
    for col in ALL_FEATURES + [TARGET_COL]:
        assert col in df.columns
    pos_rate = df[TARGET_COL].mean()
    assert 0.10 <= pos_rate <= 0.45


def test_training_and_benchmark_metrics(tmp_path: Path):
    df = generate_churn_dataset(n_samples=1200, seed=42)
    summary = train_and_benchmark(df=df, artifacts_dir=tmp_path, quick=True)
    assert (tmp_path / "best_churn_model.joblib").exists()
    assert (tmp_path / "metrics.json").exists()
    smote_metrics = summary["models"]["XGBoost + SMOTE (GridSearchCV)"]
    assert 0.50 <= smote_metrics["roc_auc"] <= 1.0
    assert 0.40 <= smote_metrics["recall"] <= 1.0
    assert len(summary["top_features"]) == 10


def test_structured_explainer_fallback_schema():
    customer = {
        "tenure_months": 3,
        "monthly_charges": 95.0,
        "total_charges": 285.0,
        "support_tickets_90d": 4,
        "login_days_30d": 4,
        "late_payments_12m": 2,
        "usage_drop_pct": 45.0,
        "contract_type": "Month-to-month",
        "payment_method": "Electronic check",
        "plan_tier": "Pro",
    }
    explanation = explain_churn_prediction(customer, probability=0.82, api_key=None)
    assert isinstance(explanation, ChurnExplanation)
    assert explanation.risk_tier == "High"
    assert explanation.source == "rule_based_fallback"
    assert len(explanation.top_risk_drivers) >= 2
    assert len(explanation.recommended_actions) >= 2
