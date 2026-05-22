# Public Feature Specification — Amalia Finance Anomaly Detector

## Overview

Amalia is a public demonstration of a machine-learning-powered finance anomaly detector.
Given a set of financial and behavioural features for a single transaction event, it returns
an anomaly score, a binary label, and a plain-language explanation of the most influential
factors.

This document describes only the public-facing behaviour: inputs, outputs, anomaly categories,
explanation format, and Streamlit UX requirements. It does not describe any internal
implementation or proprietary training methodology.

---

## 1. Input Feature Schema

All inputs represent a single observation (one transaction event / one user snapshot).

### 1.1 Financial Profile Features

| Feature | Type | Description |
|---|---|---|
| `annual_income` | float ≥ 0 | Declared annual income in USD |
| `loan_amount` | float ≥ 0 | Current or requested loan principal |
| `num_previous_loans` | int ≥ 0 | Count of prior loan accounts |
| `debt_to_income` | float 0–10 | Total debt obligations / annual income |
| `utilization_rate` | float 0–1 | Credit used / credit available |
| `credit_limit` | float ≥ 0 | Total available credit limit |

### 1.2 Transaction Activity Features

| Feature | Type | Description |
|---|---|---|
| `tx_count_6m` | int ≥ 0 | Transaction count over the past 6 months |
| `tx_count_24h` | int ≥ 0 | Transaction count in the past 24 hours |
| `tx_count_1h` | int ≥ 0 | Transaction count in the past 1 hour |
| `tx_sum` | float ≥ 0 | Total transaction amount (6-month window) |
| `tx_mean` | float ≥ 0 | Mean transaction amount (6-month window) |
| `tx_max` | float ≥ 0 | Maximum single transaction (6-month window) |
| `avg_amount_24h` | float ≥ 0 | Average transaction amount in the past 24 hours |
| `amount_zscore_vs_30d` | float | Current amount z-score vs. 30-day rolling baseline |

### 1.3 Behavioural & Device Features

| Feature | Type | Description |
|---|---|---|
| `device_change_flag` | int 0/1 | 1 if a new device was detected at this event |
| `device_change_rate` | float 0–1 | Fraction of recent sessions with a device change |
| `device_distinct_count` | int ≥ 1 | Number of distinct devices seen in the past 30 days |
| `ip_change_flag` | int 0/1 | 1 if the IP address changed from last session |
| `platform_tenure_days` | int ≥ 0 | Days since account creation |

### 1.4 Geolocation Features

| Feature | Type | Description |
|---|---|---|
| `impossible_travel_flag` | int 0/1 | 1 if velocity between geo-locations is physically impossible |
| `geo_distance_from_last` | float ≥ 0 | Distance (km) from previous recorded location |

### 1.5 Identity & Risk Features

| Feature | Type | Description |
|---|---|---|
| `identity_mismatch_score` | float 0–1 | Degree of mismatch between supplied identity fields |
| `synthetic_identity_score` | float 0–1 | Model-estimated likelihood of synthetic identity |
| `kyc_completed_flag` | int 0/1 | 1 if KYC verification was completed |
| `profile_drift_score` | float 0–1 | Magnitude of drift from historical behavioural profile |

### 1.6 Merchant & Payment Features

| Feature | Type | Description |
|---|---|---|
| `merchant_risk_score` | float 0–1 | Risk tier of the merchant category |
| `merchant_category` | str | Merchant category label (e.g., "travel", "retail") |
| `split_transaction_pattern` | int 0/1 | 1 if structuring/split-transaction pattern detected |
| `near_threshold_burst` | int 0/1 | 1 if multiple amounts are just below a reporting threshold |
| `retry_count_1h` | int ≥ 0 | Failed payment retries in the past hour |

### 1.7 Repayment Features

| Feature | Type | Description |
|---|---|---|
| `repayment_score` | float 0–1 | Normalised repayment reliability score |
| `delinquency_count` | int ≥ 0 | Number of past delinquency events |

---

## 2. Anomaly Categories

The system detects the following generic anomaly types. These categories drive both the
final label and the explanation copy shown to the user.

| Category | Key Signals |
|---|---|
| **Travel Anomaly** | `impossible_travel_flag=1`, high `geo_distance_from_last`, short time between distant locations |
| **Loan Max-Out** | High `utilization_rate`, recent `loan_amount` near `credit_limit`, elevated `debt_to_income` |
| **High-Value Transaction** | Large `amount_zscore_vs_30d`, `tx_max` far above `tx_mean`, single large amount relative to income |
| **Velocity Spike** | High `tx_count_1h` or `tx_count_24h`, elevated `retry_count_1h`, `near_threshold_burst=1` |
| **Account Behaviour Drift** | High `profile_drift_score`, `device_change_flag=1`, elevated `device_change_rate` |
| **High-Risk Feature Combination** | Co-occurrence of elevated `identity_mismatch_score`, `synthetic_identity_score`, `merchant_risk_score`, and `split_transaction_pattern` |
| **Normal** | No significant deviation from expected baseline behaviour |

---

## 3. Output Format

Each prediction returns a single result object with the following fields:

```json
{
  "anomaly_score": 73,
  "is_anomaly": true,
  "label": "Anomaly",
  "anomaly_category": "Velocity Spike",
  "factors": [
    {
      "feature": "tx_count_1h",
      "display_name": "Hourly Transaction Count",
      "observed_value": 18,
      "baseline_value": 2.1,
      "deviation": "8.6× above typical",
      "explanation": "18 transactions in the past hour is far above the expected rate of ~2."
    }
  ],
  "inference_backend": "onnx",
  "warnings": []
}
```

### Field Descriptions

| Field | Type | Description |
|---|---|---|
| `anomaly_score` | int 0–100 | Normalised anomaly probability (higher = more anomalous) |
| `is_anomaly` | bool | True when the model classifies the event as anomalous |
| `label` | str | "Anomaly" or "Normal" |
| `anomaly_category` | str | Most likely anomaly category (see Section 2) |
| `factors` | list | Up to 5 top contributing features, sorted by deviation magnitude |
| `inference_backend` | str | "onnx" or "sklearn" — which backend produced the result |
| `warnings` | list[str] | Any guardrail warnings (e.g., suspicious input ranges) |

### Factor Object Fields

| Field | Description |
|---|---|
| `feature` | Raw feature name |
| `display_name` | Human-readable label |
| `observed_value` | The value supplied for this event |
| `baseline_value` | Population median for this feature |
| `deviation` | Plain-language deviation string |
| `explanation` | One-sentence plain-language explanation |

---

## 4. Explanation Format

Explanations are rule-based overlays on top of the model score. They are not post-hoc
attribution (no SHAP/LIME dependency). The explanation engine:

1. Computes a z-score-like deviation of each feature from its population baseline.
2. Selects the top-N features by absolute deviation.
3. Applies category-specific rule overrides to set the `anomaly_category` label.
4. Produces one human-readable sentence per factor.
5. Produces a summary paragraph combining the top factors.

Explanation copy must be plain English, jargon-free, and must not reference internal
system names, model internals, or company identifiers.

---

## 5. Streamlit UX Requirements

### 5.1 Sidebar

- App title and tagline.
- Inference backend status (ONNX / sklearn / error).
- Link to model card.

### 5.2 Input Panel — Manual Entry Mode

- Numeric sliders/inputs for all features listed in Section 1.
- Grouped into collapsible sections: Financial Profile, Transaction Activity, Behaviour & Device, Geolocation, Identity & Risk, Merchant & Payment, Repayment.
- Sensible default values that produce a "Normal" result.

### 5.3 Scenario Picker

A dropdown or radio group that loads predefined feature vectors:

| Scenario | Description |
|---|---|
| Normal | Typical low-risk user |
| Travel Anomaly | Impossible-travel flags triggered |
| Loan Max-Out | Utilisation near limit after recent credit buildup |
| High-Value Transaction | Single large amount far above user baseline |
| Velocity Spike | Burst of rapid transactions in a short window |
| Account Drift | Device and behavioural drift from historical profile |

Selecting a scenario populates all slider values automatically.

### 5.4 Prediction Panel

After clicking **Run Detection**:

- Anomaly Score gauge or progress bar (0–100).
- Colour-coded label badge: green for Normal, red for Anomaly.
- Anomaly category badge.
- Inference backend tag.

### 5.5 Explanation Panel

- Header: "Why this result?"
- Ordered list of top factors with observed value, baseline, and plain-language sentence.
- Summary paragraph.
- Any warnings displayed as info/warning banners.

### 5.6 Data Explorer Tab

- Load and display synthetic demo data from `data/synthetic/`.
- Allow filtering by label.
- Show summary statistics.
- Clear label: "Synthetic demo data — not real customer data."

### 5.7 Error Handling

- If model artifacts are missing or fail to load, show a prominent error banner with:
  - Which artifact failed.
  - A developer-facing diagnostic path hint.
  - Instructions to re-download or check the `models/` directory.
- No silent fallback to a replacement model.

---

## 6. Non-Goals (Public Demo Scope)

This demo does **not**:

- Perform real-time fraud adjudication.
- Access any live data source, API, or database.
- Store user inputs.
- Produce regulatory compliance outputs.
- Serve as a credit decisioning or underwriting tool.
- Make legally binding risk assessments.
