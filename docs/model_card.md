# Model Card — Amalia Anomaly Detection Model

## Model Overview

| Attribute | Value |
|---|---|
| Model type | Anomaly detection (unsupervised) |
| Algorithm family | Isolation Forest |
| Inference formats | ONNX (`anomaly.onnx`), sklearn pipeline (`anomaly_pipeline.pkl`) |
| Status | **Legacy demo artifact** — not actively maintained |
| Training data | Synthetic / closed research dataset (not included) |

---

## Legacy Artifact Status

The model files included in this repository are pre-trained artifacts from a
prior research project. They are provided as-is for demonstration purposes only.

- The original training code is not included.
- No retraining is performed at runtime.
- No updates to the model weights are planned.

If both artifacts fail to load, the application displays a clear error and stops.
It will not silently train a replacement model.

---

## Intended Use

- **Demo and education only.** To illustrate how a financial anomaly detection
  system might work at a high level.
- **Research reference.** As a starting point for understanding anomaly detection
  approaches in financial services.

---

## Non-Intended Use

This model must **not** be used for:

- Real-time fraud detection in production systems.
- Credit scoring, underwriting, or loan decisioning.
- Regulatory compliance or anti-money-laundering (AML) adjudication.
- Know-your-customer (KYC) risk assessments on real individuals.
- Any decision that affects a real person's financial access or rights.

---

## Input Features

See `docs/PUBLIC_FEATURE_SPEC.md` Section 1 for a full list of the 32 numeric
input features. All features are expected to represent a single transaction event
for a single user.

---

## Output

- **Anomaly score:** Integer 0–100. Higher values indicate more anomalous behaviour.
- **Binary label:** "Anomaly" (score ≥ 50) or "Normal".
- **Anomaly category:** Heuristic label from the explanation engine (not from the
  model itself).

---

## Evaluation and Performance

Because the training data and ground-truth labels are not included in this
repository, formal performance metrics (precision, recall, AUC) cannot be reported
for this artifact.

The model was trained on a synthetic dataset designed to mimic realistic financial
transaction patterns. Performance on real-world data is unknown.

---

## Data and Privacy

- No real customer data was used to train this demo artifact (to the best knowledge
  of the demo's authors).
- No customer data is processed or stored at runtime.
- The synthetic demo data in `data/synthetic/` is artificially generated and contains
  no personally identifiable information.

---

## Fairness and Bias

This model has not been audited for demographic bias. It should not be applied to
real individuals in any context where fairness, equal treatment, or regulatory
compliance is required.

---

## Risks

| Risk | Notes |
|---|---|
| False positives | The model may flag normal activity as anomalous. |
| False negatives | The model may miss novel fraud patterns not in training data. |
| Distribution shift | The synthetic training distribution may not reflect real-world data. |
| Concept drift | Financial fraud patterns evolve; a static model becomes stale. |
| Pickle deserialization | Loading `.pkl` files executes code. Only load from trusted sources. |

---

## Limitations

- Outputs are not calibrated probabilities. The 0–100 score is a heuristic transform.
- Anomaly categories are rule-based overlays, not model-derived.
- The 32-feature schema is fixed; missing or extra features will cause inference errors.

---

## Responsible Use

Anyone deploying this model outside of the demo context should:

1. Re-evaluate on a representative, labelled real-world dataset.
2. Conduct bias and fairness audits.
3. Replace the pickle artifact with a reproducibly trained, version-controlled model.
4. Implement access controls and audit logging.
5. Consult legal and compliance advisors before use in regulated financial services.
