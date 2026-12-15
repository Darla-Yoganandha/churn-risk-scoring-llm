"""Dataset generation and preprocessing schema for customer churn scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_tickets_90d",
    "login_days_30d",
    "late_payments_12m",
    "usage_drop_pct",
]

CATEGORICAL_FEATURES = [
    "contract_type",
    "payment_method",
    "plan_tier",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL = "churn"


def generate_churn_dataset(n_samples: int = 7043, seed: int = 42) -> pd.DataFrame:
    """Create a realistic imbalanced SaaS/Telco customer churn dataset (~18-22% positive rate)."""
    rng = np.random.default_rng(seed)

    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_samples,
        p=[0.55, 0.24, 0.21],
    )
    payment_method = rng.choice(
        ["Electronic check", "Credit card", "Bank transfer", "Auto-pay"],
        size=n_samples,
        p=[0.34, 0.24, 0.22, 0.20],
    )
    plan_tier = rng.choice(
        ["Basic", "Standard", "Pro"],
        size=n_samples,
        p=[0.35, 0.42, 0.23],
    )

    tenure_months = np.where(
        contract_type == "Month-to-month",
        rng.integers(1, 36, size=n_samples),
        rng.integers(12, 72, size=n_samples),
    )

    base_charge = np.select(
        [plan_tier == "Basic", plan_tier == "Standard", plan_tier == "Pro"],
        [35.0, 68.0, 102.0],
    )
    monthly_charges = np.round(
        np.clip(base_charge + rng.normal(0, 12, size=n_samples), 19.0, 135.0), 2
    )
    total_charges = np.round(
        np.maximum(monthly_charges * tenure_months + rng.normal(0, 40, size=n_samples), monthly_charges),
        2,
    )

    support_tickets_90d = rng.poisson(
        np.where(contract_type == "Month-to-month", 2.1, 0.9), size=n_samples
    )
    login_days_30d = np.clip(
        rng.normal(np.where(contract_type == "Month-to-month", 12, 20), 6, size=n_samples).astype(int),
        0,
        30,
    )
    late_payments_12m = rng.poisson(
        np.where(payment_method == "Electronic check", 1.3, 0.4), size=n_samples
    )
    usage_drop_pct = np.round(
        np.clip(rng.normal(15, 22, size=n_samples), -35.0, 95.0), 1
    )

    # Nonlinear log-odds simulating realistic churn drivers + interaction effects
    logit = (
        -2.55
        + 1.35 * (contract_type == "Month-to-month").astype(float)
        - 0.85 * (contract_type == "Two year").astype(float)
        + 0.65 * (payment_method == "Electronic check").astype(float)
        - 0.032 * tenure_months
        + 0.016 * (monthly_charges - 55.0)
        + 0.42 * support_tickets_90d
        - 0.095 * login_days_30d
        + 0.48 * late_payments_12m
        + 0.028 * np.maximum(usage_drop_pct, 0.0)
        + 0.45 * ((support_tickets_90d >= 3) & (usage_drop_pct >= 25)).astype(float)
    )
    probs = 1.0 / (1.0 + np.exp(-logit))
    churn = (rng.random(n_samples) < probs).astype(int)

    return pd.DataFrame(
        {
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "support_tickets_90d": support_tickets_90d,
            "login_days_30d": login_days_30d,
            "late_payments_12m": late_payments_12m,
            "usage_drop_pct": usage_drop_pct,
            "contract_type": contract_type,
            "payment_method": payment_method,
            "plan_tier": plan_tier,
            TARGET_COL: churn,
        }
    )
