# Architecture Notes

## Component Overview

```
┌─────────────┐     scenario / manual input
│   app.py    │─────────────────────────────────────────────┐
│  (Streamlit)│                                             │
└─────────────┘                                             ▼
       │                                        ┌─────────────────────┐
       │  loads once                            │   input_schema.py   │
       ▼                                        │  ObservationRecord  │
┌──────────────────┐                            └──────────┬──────────┘
│ artifact_loader  │                                       │
│  .load_artifacts │                                       ▼
│                  │                            ┌─────────────────────┐
│  1. Try ONNX     │                            │  feature_builder.py │
│  2. Try sklearn  │                            │  → numpy / DataFrame│
│  3. Error state  │                            └──────────┬──────────┘
└──────┬───────────┘                                       │
       │ LoadedArtifacts                                   ▼
       └─────────────────────────────────────► ┌─────────────────────┐
                                               │prediction_service.py│
                                               │  → PredictionResult │
                                               └──────────┬──────────┘
                                                          │
                                                          ▼
                                               ┌─────────────────────┐
                                               │explanation_engine.py│
                                               │  → AnomalyExplain.  │
                                               └─────────────────────┘
```

## Inference Path

1. `artifact_loader.load_artifacts()` is called once (cached by Streamlit).
2. It attempts to create an ONNX `InferenceSession` from `models/anomaly.onnx`.
3. On failure, it loads the sklearn pipeline from `models/anomaly_pipeline.pkl` via joblib.
4. On both failures, it returns a `LoadedArtifacts` object with `ready=False`.

The app checks `artifacts.ready` before allowing any prediction. If not ready,
it shows a descriptive error to the user and exits early.

## Feature Engineering

`feature_builder.py` converts an `ObservationRecord` into:
- A `numpy` float32 array (for ONNX).
- A `pandas` DataFrame with named columns (for sklearn).

The `merchant_category` string is label-encoded to an integer index in both paths.

## Explanation Engine

Explanations are computed independently of the model's internal feature importances.
The engine:

1. Computes a robust z-score for each feature: `(value - baseline) / scale`.
2. Ranks features by absolute deviation.
3. Applies hand-written category rules to determine the anomaly category.
4. Generates one plain-language sentence per top-N factor.

This design avoids SHAP/LIME dependencies and keeps the explanation path auditable.

## Anomaly Score Normalisation

The raw model output (e.g., Isolation Forest decision function) is negated and
passed through a sigmoid scaled by a factor of 3. This maps:

- Very anomalous (raw ≈ -0.5) → score ≈ 82
- Borderline (raw ≈ 0) → score ≈ 50
- Normal (raw ≈ +0.3) → score ≈ 27

The threshold for labelling an event "Anomaly" is score ≥ 50 (configurable in
`settings.ANOMALY_SCORE_THRESHOLD`).

## Settings

All paths and tuneable parameters live in `amalia/settings.py`. Paths are resolved
relative to `REPO_ROOT` (the directory containing `app.py`), so there are no
hardcoded absolute paths in the codebase.
