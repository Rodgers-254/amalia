"""Central configuration for Amalia."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

MODELS_DIR = REPO_ROOT / "models"
DATA_DIR = REPO_ROOT / "data" / "synthetic"

ONNX_MODEL_PATH = MODELS_DIR / "anomaly.onnx"
PKL_MODEL_PATH = MODELS_DIR / "anomaly_pipeline.pkl"

ANOMALY_SCORE_THRESHOLD = 50  # scores ≥ this are labelled "Anomaly"

# Population baseline medians used by the explanation engine.
# These are representative reference values for a synthetic demo population.
FEATURE_BASELINES: dict[str, float] = {
    "annual_income": 45_000.0,
    "loan_amount": 5_000.0,
    "num_previous_loans": 2.0,
    "debt_to_income": 0.35,
    "utilization_rate": 0.30,
    "credit_limit": 15_000.0,
    "tx_count_6m": 60.0,
    "tx_count_24h": 3.0,
    "tx_count_1h": 0.5,
    "tx_sum": 3_500.0,
    "tx_mean": 58.0,
    "tx_max": 250.0,
    "avg_amount_24h": 55.0,
    "amount_zscore_vs_30d": 0.0,
    "device_change_flag": 0.0,
    "device_change_rate": 0.05,
    "device_distinct_count": 1.0,
    "ip_change_flag": 0.0,
    "platform_tenure_days": 365.0,
    "impossible_travel_flag": 0.0,
    "geo_distance_from_last": 5.0,
    "identity_mismatch_score": 0.05,
    "synthetic_identity_score": 0.05,
    "kyc_completed_flag": 1.0,
    "profile_drift_score": 0.05,
    "merchant_risk_score": 0.15,
    "split_transaction_pattern": 0.0,
    "near_threshold_burst": 0.0,
    "retry_count_1h": 0.0,
    "repayment_score": 0.80,
    "delinquency_count": 0.0,
}

# Robust scale (IQR-like) used to normalise deviations in explanations.
FEATURE_SCALES: dict[str, float] = {
    "annual_income": 25_000.0,
    "loan_amount": 4_000.0,
    "num_previous_loans": 2.0,
    "debt_to_income": 0.20,
    "utilization_rate": 0.25,
    "credit_limit": 10_000.0,
    "tx_count_6m": 40.0,
    "tx_count_24h": 3.0,
    "tx_count_1h": 1.0,
    "tx_sum": 2_500.0,
    "tx_mean": 40.0,
    "tx_max": 200.0,
    "avg_amount_24h": 40.0,
    "amount_zscore_vs_30d": 1.5,
    "device_change_flag": 0.5,
    "device_change_rate": 0.10,
    "device_distinct_count": 1.0,
    "ip_change_flag": 0.5,
    "platform_tenure_days": 300.0,
    "impossible_travel_flag": 0.5,
    "geo_distance_from_last": 50.0,
    "identity_mismatch_score": 0.15,
    "synthetic_identity_score": 0.15,
    "kyc_completed_flag": 0.5,
    "profile_drift_score": 0.20,
    "merchant_risk_score": 0.20,
    "split_transaction_pattern": 0.5,
    "near_threshold_burst": 0.5,
    "retry_count_1h": 1.0,
    "repayment_score": 0.20,
    "delinquency_count": 1.0,
}
