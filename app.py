"""Streamlit Dashboard for Churn & Risk Scoring Engine with LLM Explainability."""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.data import ALL_FEATURES
from src.explainer import classify_risk_tier, explain_churn_prediction
from src.train import ARTIFACTS_DIR, train_and_benchmark

load_dotenv()

st.set_page_config(page_title="Churn & Risk Scoring Engine", layout="wide")


@st.cache_resource
def load_model_and_metrics():
    model_path = ARTIFACTS_DIR / "best_churn_model.joblib"
    metrics_path = ARTIFACTS_DIR / "metrics.json"
    if not model_path.exists() or not metrics_path.exists():
        metrics = train_and_benchmark()
    else:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    model = joblib.load(model_path)
    return model, metrics


model, metrics = load_model_and_metrics()

st.title("Customer Churn & Risk Scoring Engine")
st.caption("XGBoost + SMOTE + GridSearchCV Pipeline with Google Gemini Structured Retention Explainability")

with st.sidebar:
    st.header("LLM Configuration")
    gemini_key = st.text_input(
        "Gemini API Key (optional)",
        value=os.environ.get("GEMINI_API_KEY", ""),
        type="password",
        help="Uses Gemini 2.5 Flash structured JSON outputs when provided; falls back cleanly to deterministic explanations otherwise.",
    )
    st.divider()
    best_m = metrics["models"]["XGBoost + SMOTE (GridSearchCV)"]
    st.metric("Best ROC-AUC", f"{best_m['roc_auc']:.3f}")
    st.metric("Churn Recall (SMOTE)", f"{best_m['recall']:.1%}", delta=f"+{metrics['recall_gain_over_baseline_xgb']:.1%} vs. No-SMOTE")
    st.metric("Training Dataset", f"{metrics['dataset_rows']:,} accounts")

tab1, tab2, tab3 = st.tabs(["Single Customer Scoring", "Model Benchmarks", "Batch CSV Scoring"])

with tab1:
    col_in, col_out = st.columns([1.05, 1.25], gap="large")
    with col_in:
        st.subheader("Customer Profile")
        c1, c2 = st.columns(2)
        contract_type = c1.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        payment_method = c2.selectbox("Payment Method", ["Electronic check", "Credit card", "Bank transfer", "Auto-pay"])
        plan_tier = c1.selectbox("Plan Tier", ["Basic", "Standard", "Pro"], index=1)
        tenure_months = c2.slider("Tenure (Months)", 1, 72, 5)
        monthly_charges = c1.slider("Monthly Charges ($)", 19.0, 135.0, 82.0)
        total_charges = round(monthly_charges * tenure_months, 2)
        support_tickets_90d = c2.slider("Support Tickets (90d)", 0, 10, 4)
        login_days_30d = c1.slider("Active Login Days (30d)", 0, 30, 6)
        late_payments_12m = c2.slider("Late Payments (12m)", 0, 6, 2)
        usage_drop_pct = st.slider("Usage Drop % (MoM)", -35.0, 95.0, 38.0)

        customer_dict = {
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
        }

    with col_out:
        st.subheader("Risk Score & Gemini Retention Plan")
        input_df = pd.DataFrame([customer_dict])[ALL_FEATURES]
        prob = float(model.predict_proba(input_df)[0, 1])
        tier = classify_risk_tier(prob)

        m1, m2 = st.columns(2)
        m1.metric("Predicted Churn Probability", f"{prob:.1%}")
        m2.metric("Risk Tier", tier)

        explanation = explain_churn_prediction(
            customer_dict,
            prob,
            top_global_features=metrics.get("top_features", []),
            api_key=gemini_key or None,
        )
        st.info(explanation.executive_summary)
        st.caption(f"Explanation Source: `{explanation.source}`")

        st.markdown("**Top Risk Drivers**")
        for drv in explanation.top_risk_drivers:
            st.markdown(f"- {drv}")

        st.markdown("**Recommended Retention Actions**")
        for act in explanation.recommended_actions:
            st.markdown(f"- {act}")

        st.markdown("**Draft Outreach Message**")
        st.code(explanation.outreach_message, language=None)

with tab2:
    st.subheader("Model Comparison (Stratified 80/20 Test Split)")
    bench_rows = []
    for name, vals in metrics["models"].items():
        bench_rows.append(
            {
                "Model": name,
                "Recall": vals["recall"],
                "Precision": vals["precision"],
                "F1": vals["f1"],
                "ROC-AUC": vals["roc_auc"],
                "PR-AUC": vals["pr_auc"],
            }
        )
    bench_df = pd.DataFrame(bench_rows)
    st.dataframe(bench_df.style.format({c: "{:.4f}" for c in ["Recall", "Precision", "F1", "ROC-AUC", "PR-AUC"]}), use_container_width=True)

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("**Top Global Feature Importances (XGBoost + SMOTE)**")
        feat_df = pd.DataFrame(metrics["top_features"]).sort_values("importance", ascending=True)
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.barh(feat_df["feature"], feat_df["importance"], color="#0b5394")
        ax.set_xlabel("Importance")
        fig.tight_layout()
        st.pyplot(fig)

    with c_right:
        st.markdown("**Best GridSearchCV Hyperparameters**")
        st.json(metrics["best_params"])
        st.markdown(f"- **Positive Class Rate:** {metrics['positive_churn_rate']:.1%}")
        st.markdown(f"- **5-Fold CV ROC-AUC:** {metrics['best_cv_roc_auc']:.4f}")

with tab3:
    st.subheader("Batch Customer Risk Scoring")
    uploaded = st.file_uploader("Upload customer CSV with required feature columns", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        missing = [c for c in ALL_FEATURES if c not in batch_df.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
        else:
            probs = model.predict_proba(batch_df[ALL_FEATURES])[:, 1]
            out_df = batch_df.copy()
            out_df["churn_probability"] = probs.round(4)
            out_df["risk_tier"] = [classify_risk_tier(p) for p in probs]
            out_df = out_df.sort_values("churn_probability", ascending=False)
            st.dataframe(out_df.head(50), use_container_width=True)
            st.download_button(
                "Download Scored Customers CSV",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="scored_churn_customers.csv",
                mime="text/csv",
            )
