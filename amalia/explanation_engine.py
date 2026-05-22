"""Rule-based explanation overlay for anomaly predictions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from amalia.input_schema import ObservationRecord
from amalia.prediction_service import PredictionResult
from amalia.settings import FEATURE_BASELINES, FEATURE_SCALES

# Human-readable names for features shown to the end user.
DISPLAY_NAMES: dict[str, str] = {
    "annual_income": "Annual Income",
    "loan_amount": "Loan Amount",
    "num_previous_loans": "Previous Loans",
    "debt_to_income": "Debt-to-Income Ratio",
    "utilization_rate": "Credit Utilisation",
    "credit_limit": "Credit Limit",
    "tx_count_6m": "Transactions (6 months)",
    "tx_count_24h": "Transactions (24 hours)",
    "tx_count_1h": "Transactions (1 hour)",
    "tx_sum": "Total Transaction Amount",
    "tx_mean": "Avg. Transaction Amount",
    "tx_max": "Largest Transaction",
    "avg_amount_24h": "Avg. Amount (24 hours)",
    "amount_zscore_vs_30d": "Amount Z-Score vs 30-Day Baseline",
    "device_change_flag": "New Device Detected",
    "device_change_rate": "Device Change Rate",
    "device_distinct_count": "Distinct Devices (30 days)",
    "ip_change_flag": "IP Address Change",
    "platform_tenure_days": "Account Tenure (days)",
    "impossible_travel_flag": "Impossible Travel Detected",
    "geo_distance_from_last": "Distance from Last Location (km)",
    "identity_mismatch_score": "Identity Mismatch Score",
    "synthetic_identity_score": "Synthetic Identity Score",
    "kyc_completed_flag": "KYC Completed",
    "profile_drift_score": "Profile Drift Score",
    "merchant_risk_score": "Merchant Risk Score",
    "split_transaction_pattern": "Split Transaction Pattern",
    "near_threshold_burst": "Near-Threshold Burst",
    "retry_count_1h": "Payment Retries (1 hour)",
    "repayment_score": "Repayment Score",
    "delinquency_count": "Past Delinquencies",
}

# Anomaly category detection rules (ordered by priority).
_CATEGORY_RULES: list[tuple[str, callable]] = [
    (
        "Travel Anomaly",
        lambda r: r.impossible_travel_flag == 1 or r.geo_distance_from_last > 500,
    ),
    (
        "Velocity Spike",
        lambda r: r.tx_count_1h > 10 or r.retry_count_1h > 5 or r.near_threshold_burst == 1,
    ),
    (
        "Loan Max-Out",
        lambda r: r.utilization_rate > 0.85 and r.loan_amount > 0.8 * r.credit_limit,
    ),
    (
        "High-Value Transaction",
        lambda r: r.amount_zscore_vs_30d > 3.0 or r.tx_max > 5 * r.tx_mean,
    ),
    (
        "Account Behaviour Drift",
        lambda r: r.profile_drift_score > 0.6 or r.device_change_rate > 0.5,
    ),
    (
        "High-Risk Feature Combination",
        lambda r: (
            r.identity_mismatch_score > 0.5
            and r.synthetic_identity_score > 0.4
            and r.merchant_risk_score > 0.6
        ),
    ),
]


@dataclass
class FactorExplanation:
    feature: str
    display_name: str
    observed_value: float
    baseline_value: float
    deviation: str
    explanation: str


@dataclass
class AnomalyExplanation:
    anomaly_category: str
    factors: list[FactorExplanation] = field(default_factory=list)
    summary: str = ""


def _robust_deviation(value: float, baseline: float, scale: float) -> float:
    """Signed deviation in units of the feature's typical spread."""
    if scale == 0:
        return 0.0
    return (value - baseline) / scale


def _format_deviation(z: float, feature: str) -> str:
    abs_z = abs(z)
    direction = "above" if z > 0 else "below"
    if abs_z < 1.0:
        return f"within normal range ({abs_z:.1f}× typical spread)"
    if abs_z < 2.0:
        return f"moderately {direction} typical ({abs_z:.1f}× spread)"
    if abs_z < 4.0:
        return f"notably {direction} typical ({abs_z:.1f}× spread)"
    return f"far {direction} typical ({abs_z:.1f}× spread)"


def _one_sentence(feature: str, display: str, observed: float, baseline: float, z: float) -> str:
    direction = "higher" if z > 0 else "lower"
    if abs(z) < 1.0:
        return f"{display} ({observed:.2g}) is close to the expected baseline of {baseline:.2g}."
    return (
        f"{display} is {abs(z):.1f}× {direction} than expected "
        f"(observed: {observed:.2g}, baseline: {baseline:.2g})."
    )


def _detect_category(record: ObservationRecord, is_anomaly: bool) -> str:
    if not is_anomaly:
        return "Normal"
    for category, rule in _CATEGORY_RULES:
        try:
            if rule(record):
                return category
        except Exception:
            continue
    return "Anomaly (unclassified)"


def explain(
    record: ObservationRecord,
    result: PredictionResult,
    top_n: int = 5,
) -> AnomalyExplanation:
    """Produce a rule-based explanation for the prediction."""
    category = _detect_category(record, result.is_anomaly)

    raw = record.to_dict()
    raw.pop("merchant_category", None)

    scored: list[tuple[float, str]] = []
    for feature, baseline in FEATURE_BASELINES.items():
        if feature not in raw:
            continue
        scale = FEATURE_SCALES.get(feature, 1.0)
        z = _robust_deviation(float(raw[feature]), baseline, scale)
        scored.append((abs(z), feature))

    scored.sort(reverse=True)
    top_features = scored[:top_n]

    factors: list[FactorExplanation] = []
    for _, feature in top_features:
        baseline = FEATURE_BASELINES[feature]
        scale = FEATURE_SCALES.get(feature, 1.0)
        observed = float(raw[feature])
        z = _robust_deviation(observed, baseline, scale)
        display = DISPLAY_NAMES.get(feature, feature)
        factors.append(
            FactorExplanation(
                feature=feature,
                display_name=display,
                observed_value=observed,
                baseline_value=baseline,
                deviation=_format_deviation(z, feature),
                explanation=_one_sentence(feature, display, observed, baseline, z),
            )
        )

    if result.is_anomaly:
        summary = (
            f"This event was classified as an anomaly ({category}) with a score of "
            f"{result.anomaly_score}/100. "
        )
        if factors:
            top_display = factors[0].display_name
            summary += f"The most influential factor is {top_display}."
    else:
        summary = (
            f"This event appears normal (score: {result.anomaly_score}/100). "
            "No significant deviations from expected behaviour were detected."
        )

    return AnomalyExplanation(anomaly_category=category, factors=factors, summary=summary)
