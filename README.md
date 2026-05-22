# Amalia — Finance Anomaly Detection Demo

A public machine-learning demo that detects unusual patterns in financial transaction
events and explains the result in plain language.

> **Disclaimer:** This is a public demonstration project. It is not financial advice,
> credit decisioning, fraud adjudication, compliance software, or production underwriting.
> All data is synthetic. Predictions are for illustrative purposes only.

---

## What It Detects

| Category | Description |
|---|---|
| Travel Anomaly | Impossible-travel flags or extreme location jumps |
| Loan Max-Out | Credit utilisation spiked after recent credit buildup |
| High-Value Transaction | Single transaction far above the user's typical baseline |
| Velocity Spike | Burst of rapid transactions or retries in a short window |
| Account Behaviour Drift | Device/IP churn and drift from historical behaviour profile |
| High-Risk Feature Combination | Co-occurrence of identity, merchant, and pattern risk signals |

---

## Architecture

```
app.py                      Streamlit entry point
amalia/
  settings.py               Central config — paths, thresholds, baselines
  input_schema.py           ObservationRecord dataclass + validation
  feature_builder.py        Converts input to a model-ready numeric vector
  artifact_loader.py        ONNX-first, sklearn-fallback model loading
  prediction_service.py     Runs inference, returns PredictionResult
  explanation_engine.py     Rule-based factor analysis and plain-language text
  scenario_library.py       Predefined demo scenarios
models/
  anomaly.onnx              Legacy ONNX model artifact (preferred backend)
  anomaly_pipeline.pkl      Legacy sklearn pipeline artifact (fallback)
data/synthetic/
  anomaly_events.parquet    Synthetic demo event data
  anomaly_labels.parquet    Synthetic demo labels
scripts/
  generate_demo_data.py     Regenerates synthetic demo data
  sanitize_scan.py          Pre-commit sanitization checker
tests/                      pytest test suite
docs/
  PUBLIC_FEATURE_SPEC.md    Public feature specification
  architecture.md           Architecture notes
  model_card.md             Model card (intended use, limitations, risks)
```

The inference path prefers the ONNX runtime when `models/anomaly.onnx` is present.
It falls back to the sklearn pipeline loaded via joblib when ONNX is unavailable.
If both fail, the app shows a clear error — it does not silently train a replacement.

---

## Setup

```bash
# 1. Clone
git clone https://github.com/Rodgers-254/amalia.git
cd amalia

# 2. Create a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate synthetic demo data
python scripts/generate_demo_data.py

# 5. (Optional) Run the sanitize scan
python scripts/sanitize_scan.py

# 6. Run tests
python -m pytest -q
```

---

## Running the App

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Model Artifact Note

The files in `models/` are **legacy demo artifacts** produced during an earlier
research project. They are included as pre-trained binaries for demonstration
purposes only. Do not use them for production risk assessment, compliance, or
credit decisioning.

- `models/anomaly.onnx` — ONNX export, preferred for inference
- `models/anomaly_pipeline.pkl` — sklearn pipeline, used as fallback

Neither artifact will be retrained or replaced by the application at runtime.
If both files are missing, the app will display an error.

---

## Synthetic Data

All data under `data/synthetic/` is **artificially generated** using random number
generators. It contains no real customer records, no personally identifiable
information, and no proprietary company data. It is intended only to demonstrate
the data explorer tab of the Streamlit app.

To regenerate it:

```bash
python scripts/generate_demo_data.py --rows 1000 --seed 99
```

---

## Contributing

Pull requests are welcome for documentation, test coverage, and UI improvements.
Do not submit changes that include real financial data, credentials, or
proprietary model training code.

---

## License

MIT — see [LICENSE](LICENSE).
