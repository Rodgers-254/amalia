"""Feature schema, validation, and default values for a single observation."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any


# Merchant category options for the demo UI.
MERCHANT_CATEGORIES = [
    "retail",
    "travel",
    "food_and_beverage",
    "entertainment",
    "utilities",
    "healthcare",
    "financial_services",
    "online_marketplace",
    "other",
]


@dataclass
class ObservationRecord:
    """One transaction/event observation for anomaly scoring."""

    # --- Financial profile ---
    annual_income: float = 45_000.0
    loan_amount: float = 5_000.0
    num_previous_loans: int = 2
    debt_to_income: float = 0.35
    utilization_rate: float = 0.30
    credit_limit: float = 15_000.0

    # --- Transaction activity ---
    tx_count_6m: int = 60
    tx_count_24h: int = 3
    tx_count_1h: int = 0
    tx_sum: float = 3_500.0
    tx_mean: float = 58.0
    tx_max: float = 250.0
    avg_amount_24h: float = 55.0
    amount_zscore_vs_30d: float = 0.0

    # --- Behavioural & device ---
    device_change_flag: int = 0
    device_change_rate: float = 0.05
    device_distinct_count: int = 1
    ip_change_flag: int = 0
    platform_tenure_days: int = 365

    # --- Geolocation ---
    impossible_travel_flag: int = 0
    geo_distance_from_last: float = 5.0

    # --- Identity & risk ---
    identity_mismatch_score: float = 0.05
    synthetic_identity_score: float = 0.05
    kyc_completed_flag: int = 1
    profile_drift_score: float = 0.05

    # --- Merchant & payment ---
    merchant_risk_score: float = 0.15
    merchant_category: str = "retail"
    split_transaction_pattern: int = 0
    near_threshold_burst: int = 0
    retry_count_1h: int = 0

    # --- Repayment ---
    repayment_score: float = 0.80
    delinquency_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ObservationRecord":
        known = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)

    def validate(self) -> list[str]:
        """Return a list of validation warnings (non-blocking)."""
        warnings: list[str] = []
        if not (0.0 <= self.utilization_rate <= 1.5):
            warnings.append("utilization_rate is outside the expected 0–1.5 range.")
        if not (0.0 <= self.debt_to_income <= 20.0):
            warnings.append("debt_to_income is outside the expected 0–20 range.")
        if self.tx_count_1h > 200:
            warnings.append("tx_count_1h > 200 — verify this is not a data error.")
        if self.annual_income < 0:
            warnings.append("annual_income is negative.")
        return warnings
