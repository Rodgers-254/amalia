"""
Generate fresh synthetic demo data for the Amalia data explorer tab.

Produces:
  data/synthetic/anomaly_events.parquet  — feature rows
  data/synthetic/anomaly_labels.parquet  — matching labels

Data is entirely artificial. It is not derived from any real customer,
company, or proprietary dataset.

Usage:
    python scripts/generate_demo_data.py [--rows N] [--seed S]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "data" / "synthetic"

RNG = np.random.default_rng(42)


def _make_events(n: int, rng: np.random.Generator) -> pd.DataFrame:
    normal_n = int(n * 0.80)
    anom_n = n - normal_n

    def normal_block(size: int) -> dict:
        return {
            "annual_income": rng.normal(45_000, 12_000, size).clip(10_000, 200_000),
            "loan_amount": rng.normal(5_000, 2_000, size).clip(0, 50_000),
            "num_previous_loans": rng.integers(0, 8, size),
            "debt_to_income": rng.beta(2, 5, size) * 1.5,
            "utilization_rate": rng.beta(2, 5, size),
            "credit_limit": rng.normal(15_000, 5_000, size).clip(1_000, 80_000),
            "tx_count_6m": rng.integers(10, 120, size),
            "tx_count_24h": rng.integers(0, 8, size),
            "tx_count_1h": rng.integers(0, 3, size),
            "tx_sum": rng.normal(3_500, 1_000, size).clip(0, 50_000),
            "tx_mean": rng.normal(58, 20, size).clip(5, 500),
            "tx_max": rng.normal(250, 80, size).clip(10, 2_000),
            "avg_amount_24h": rng.normal(55, 20, size).clip(0, 2_000),
            "amount_zscore_vs_30d": rng.normal(0, 0.8, size),
            "device_change_flag": rng.integers(0, 2, size, endpoint=False) * rng.binomial(1, 0.05, size),
            "device_change_rate": rng.beta(1, 20, size),
            "device_distinct_count": rng.integers(1, 3, size),
            "ip_change_flag": rng.binomial(1, 0.05, size),
            "platform_tenure_days": rng.integers(30, 1_500, size),
            "impossible_travel_flag": np.zeros(size, dtype=int),
            "geo_distance_from_last": rng.exponential(10, size).clip(0, 100),
            "identity_mismatch_score": rng.beta(1, 20, size),
            "synthetic_identity_score": rng.beta(1, 20, size),
            "kyc_completed_flag": rng.binomial(1, 0.95, size),
            "profile_drift_score": rng.beta(1, 15, size),
            "merchant_risk_score": rng.beta(2, 10, size),
            "split_transaction_pattern": np.zeros(size, dtype=int),
            "near_threshold_burst": np.zeros(size, dtype=int),
            "retry_count_1h": rng.integers(0, 2, size),
            "repayment_score": rng.beta(8, 2, size),
            "delinquency_count": rng.integers(0, 2, size),
        }

    def anomaly_block(size: int) -> dict:
        block = normal_block(size)
        # Spike anomalous fields
        block["tx_count_1h"] = rng.integers(8, 30, size)
        block["tx_count_24h"] = rng.integers(15, 60, size)
        block["amount_zscore_vs_30d"] = rng.uniform(3.5, 12, size)
        block["impossible_travel_flag"] = rng.binomial(1, 0.4, size)
        block["geo_distance_from_last"] = rng.uniform(500, 12_000, size)
        block["device_change_flag"] = np.ones(size, dtype=int)
        block["device_change_rate"] = rng.uniform(0.5, 1.0, size)
        block["device_distinct_count"] = rng.integers(3, 8, size)
        block["ip_change_flag"] = np.ones(size, dtype=int)
        block["identity_mismatch_score"] = rng.uniform(0.4, 0.9, size)
        block["synthetic_identity_score"] = rng.uniform(0.3, 0.9, size)
        block["utilization_rate"] = rng.uniform(0.80, 1.05, size).clip(0, 1.1)
        block["profile_drift_score"] = rng.uniform(0.6, 1.0, size)
        block["retry_count_1h"] = rng.integers(3, 15, size)
        block["near_threshold_burst"] = rng.binomial(1, 0.6, size)
        block["split_transaction_pattern"] = rng.binomial(1, 0.5, size)
        block["merchant_risk_score"] = rng.uniform(0.5, 1.0, size)
        block["delinquency_count"] = rng.integers(1, 6, size)
        return block

    norm = pd.DataFrame(normal_block(normal_n))
    anom = pd.DataFrame(anomaly_block(anom_n))
    df = pd.concat([norm, anom], ignore_index=True)

    # Shuffle
    df = df.sample(frac=1, random_state=0).reset_index(drop=True)
    df["event_id"] = [f"evt_{i:06d}" for i in range(len(df))]
    return df


def _make_labels(events: pd.DataFrame) -> pd.DataFrame:
    # Reconstruct which rows are anomalous from signals (heuristic on generated data).
    is_anomaly = (
        (events["tx_count_1h"] >= 8)
        | (events["amount_zscore_vs_30d"] >= 3.5)
        | (events["impossible_travel_flag"] == 1)
        | (events["identity_mismatch_score"] >= 0.4)
    )
    return pd.DataFrame(
        {
            "event_id": events["event_id"],
            "is_anomaly": is_anomaly.astype(bool),
            "label": is_anomaly.map({True: "Anomaly", False: "Normal"}),
        }
    )


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic demo data for Amalia.")
    parser.add_argument("--rows", type=int, default=500, help="Number of rows to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Generating {args.rows} synthetic rows (seed={args.seed})…")
    events = _make_events(args.rows, rng)
    labels = _make_labels(events)

    events_path = OUT_DIR / "anomaly_events.parquet"
    labels_path = OUT_DIR / "anomaly_labels.parquet"

    events.to_parquet(events_path, index=False)
    labels.to_parquet(labels_path, index=False)

    print(f"Wrote {events_path} ({len(events)} rows)")
    print(f"Wrote {labels_path} ({len(labels)} rows)")
    print(f"Anomaly rate: {labels['is_anomaly'].mean():.1%}")


if __name__ == "__main__":
    main()
