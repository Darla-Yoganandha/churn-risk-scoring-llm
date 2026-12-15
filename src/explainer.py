"""Structured JSON churn explainability powered by Google Gemini API (with offline fallback)."""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, Field


class ChurnExplanation(BaseModel):
    risk_tier: Literal["Low", "Medium", "High"]
    executive_summary: str = Field(..., description="2-sentence plain-English summary of why the customer is at risk.")
    top_risk_drivers: list[str] = Field(..., min_length=2, max_length=4)
    recommended_actions: list[str] = Field(..., min_length=2, max_length=4)
    outreach_message: str = Field(..., description="Short personalized retention outreach draft.")
    source: Literal["gemini", "rule_based_fallback"] = "gemini"


def classify_risk_tier(probability: float) -> Literal["Low", "Medium", "High"]:
    if probability >= 0.65:
        return "High"
    if probability >= 0.35:
        return "Medium"
    return "Low"


def _compute_local_drivers(customer: dict) -> list[str]:
    drivers: list[str] = []
    if customer.get("contract_type") == "Month-to-month":
        drivers.append("Month-to-month contract carries no long-term commitment lock-in.")
    if customer.get("support_tickets_90d", 0) >= 3:
        drivers.append(f"Elevated support friction ({customer['support_tickets_90d']} tickets in last 90 days).")
    if customer.get("usage_drop_pct", 0) >= 20:
        drivers.append(f"Product usage dropped by {customer['usage_drop_pct']}% recently.")
    if customer.get("late_payments_12m", 0) >= 2:
        drivers.append(f"Billing instability ({customer['late_payments_12m']} late payments in 12 months).")
    if customer.get("login_days_30d", 30) <= 8:
        drivers.append(f"Low recent engagement ({customer['login_days_30d']} active days in last 30 days).")
    if customer.get("tenure_months", 24) <= 6:
        drivers.append(f"Early-lifecycle account ({customer['tenure_months']} months tenure).")
    if not drivers:
        drivers.append("Stable usage and tenure keep baseline risk relatively contained.")
        drivers.append(f"Current plan ({customer.get('plan_tier', 'Standard')}) pricing vs. engagement remains balanced.")
    return drivers[:4]


def _rule_based_fallback(customer: dict, probability: float) -> ChurnExplanation:
    tier = classify_risk_tier(probability)
    drivers = _compute_local_drivers(customer)

    if tier == "High":
        summary = (
            f"Customer carries a {probability:.0%} predicted churn probability driven primarily by contract flexibility "
            f"and recent engagement/support signals. Immediate proactive retention outreach is recommended."
        )
        actions = [
            "Assign a Customer Success check-in within 48 hours to resolve open support issues.",
            "Offer a 15-20% annual-plan migration credit to lock in retention.",
            "Run a guided onboarding/feature-adoption session to reverse recent usage decline.",
        ]
        outreach = (
            "Hi! We noticed a few recent support requests on your account and want to make sure everything is running "
            "smoothly. We'd love to offer a complimentary onboarding tune-up plus an exclusive annual upgrade credit."
        )
    elif tier == "Medium":
        summary = (
            f"Customer shows a moderate {probability:.0%} churn risk with early warning signs in engagement or billing. "
            f"Targeted value reinforcement can prevent escalation."
        )
        actions = [
            "Send an automated product tips digest highlighting underused features in their tier.",
            "Enable auto-pay reminder incentive if billing friction is present.",
        ]
        outreach = (
            "Hi! Here is a quick walkthrough of time-saving workflows included in your plan—reply if you'd like a "
            "15-minute review with our team."
        )
    else:
        summary = (
            f"Customer has a low {probability:.0%} churn probability supported by healthy engagement and tenure. "
            f"Maintain standard lifecycle touchpoints."
        )
        actions = [
            "Keep on standard quarterly value check-in cadence.",
            "Consider for referral or case-study invitation.",
        ]
        outreach = "Thanks for being with us! Let us know if you'd like early access to upcoming product features."

    return ChurnExplanation(
        risk_tier=tier,
        executive_summary=summary,
        top_risk_drivers=drivers,
        recommended_actions=actions,
        outreach_message=outreach,
        source="rule_based_fallback",
    )


def explain_churn_prediction(
    customer: dict,
    probability: float,
    top_global_features: list[dict] | None = None,
    api_key: str | None = None,
) -> ChurnExplanation:
    """Generate structured JSON churn explanation via Gemini API, falling back cleanly if no key is set."""
    resolved_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not resolved_key:
        return _rule_based_fallback(customer, probability)

    try:
        from google import genai
        from google.genai import types

        tier = classify_risk_tier(probability)
        feature_context = ", ".join(
            f"{item['feature']} ({item['importance']})" for item in (top_global_features or [])[:5]
        )
        prompt = (
            f"You are a senior Customer Retention AI Analyst.\n"
            f"Predicted churn probability: {probability:.1%} (Tier: {tier}).\n"
            f"Top global model drivers: {feature_context or 'contract_type, support_tickets_90d, usage_drop_pct'}.\n"
            f"Customer profile JSON: {customer}\n\n"
            f"Return a concise JSON retention analysis matching the required schema. Set source='gemini'."
        )
        client = genai.Client(api_key=resolved_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ChurnExplanation,
                temperature=0.2,
            ),
        )
        parsed = ChurnExplanation.model_validate_json(response.text)
        parsed.source = "gemini"
        parsed.risk_tier = tier
        return parsed
    except Exception:
        return _rule_based_fallback(customer, probability)
