"""Convert an ObservationRecord into a model-ready numeric feature vector."""

from __future__ import annotations

import numpy as np
import pandas as pd

from amalia.input_schema import MERCHANT_CATEGORIES, ObservationRecord

# Ordered list of numeric features the model expects.
# The merchant_category string is encoded as a numeric index.
NUMERIC_FEATURES = [
    "annual_income",
    "loan_amount",
    "num_previous_loans",
    "debt_to_income",
    "utilization_rate",
    "credit_limit",
    "tx_count_6m",
    "tx_count_24h",
    "tx_count_1h",
    "tx_sum",
    "tx_mean",
    "tx_max",
    "avg_amount_24h",
    "amount_zscore_vs_30d",
    "device_change_flag",
    "device_change_rate",
    "device_distinct_count",
    "ip_change_flag",
    "platform_tenure_days",
    "impossible_travel_flag",
    "geo_distance_from_last",
    "identity_mismatch_score",
    "synthetic_identity_score",
    "kyc_completed_flag",
    "profile_drift_score",
    "merchant_risk_score",
    "merchant_category_encoded",
    "split_transaction_pattern",
    "near_threshold_burst",
    "retry_count_1h",
    "repayment_score",
    "delinquency_count",
]


def encode_merchant_category(category: str) -> int:
    try:
        return MERCHANT_CATEGORIES.index(category)
    except ValueError:
        return len(MERCHANT_CATEGORIES)  # unknown → out-of-range sentinel


def build_feature_vector(record: ObservationRecord) -> np.ndarray:
    """Return a 1×N float32 numpy array ready for model inference."""
    raw = record.to_dict()
    raw["merchant_category_encoded"] = encode_merchant_category(raw.pop("merchant_category"))

    vector = np.array([raw[f] for f in NUMERIC_FEATURES], dtype=np.float32)
    return vector.reshape(1, -1)


def build_feature_dataframe(record: ObservationRecord) -> pd.DataFrame:
    """Return a one-row DataFrame with named columns for sklearn pipelines."""
    raw = record.to_dict()
    raw["merchant_category_encoded"] = encode_merchant_category(raw.pop("merchant_category"))
    return pd.DataFrame([raw])[NUMERIC_FEATURES]
