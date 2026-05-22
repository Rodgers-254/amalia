"""Amalia — Finance Anomaly Detection Demo (Streamlit)."""

from __future__ import annotations

import functools

import streamlit as st

# --- Page config must be first Streamlit call ---
st.set_page_config(
    page_title="Amalia · Finance Anomaly Detection",
    page_icon="🔍",
    layout="wide",
)

from amalia.artifact_loader import load_artifacts
from amalia.explanation_engine import explain
from amalia.input_schema import MERCHANT_CATEGORIES, ObservationRecord
from amalia.prediction_service import predict
from amalia.scenario_library import SCENARIO_NAMES, SCENARIOS


# ---------------------------------------------------------------------------
# Cached model loading — only runs once per session
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading model artifacts…")
def get_artifacts():
    return load_artifacts()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar(artifacts):
    with st.sidebar:
        st.title("Amalia")
        st.caption("Finance Anomaly Detection Demo")
        st.divider()

        if artifacts.ready:
            st.success(f"Model backend: **{artifacts.active_backend.upper()}**")
        else:
            st.error("Model failed to load. See main panel for details.")

        st.divider()
        st.markdown("**About**")
        st.markdown(
            "Amalia detects unusual patterns in financial transaction events "
            "using a pre-trained anomaly detection model."
        )
        st.markdown("[Model Card](docs/model_card.md)")
        st.divider()
        st.caption(
            "⚠️ This is a public demo. Not financial advice, credit decisioning, "
            "fraud adjudication, or compliance software."
        )


# ---------------------------------------------------------------------------
# Input helpers
# ---------------------------------------------------------------------------

def _num(label, value, min_val=0.0, max_val=1e9, step=1.0, fmt="%.2f", help_text=""):
    return st.number_input(label, value=float(value), min_value=float(min_val),
                           max_value=float(max_val), step=float(step), format=fmt, help=help_text)


def _slider_f(label, value, lo, hi, step=0.01):
    return st.slider(label, min_value=float(lo), max_value=float(hi),
                     value=float(value), step=float(step))


def _flag(label, value):
    return int(st.checkbox(label, value=bool(value)))


def build_record_from_ui(defaults: ObservationRecord) -> ObservationRecord:
    d = defaults

    with st.expander("Financial Profile", expanded=True):
        c1, c2, c3 = st.columns(3)
        annual_income = c1.number_input("Annual Income ($)", value=d.annual_income, min_value=0.0, step=1000.0)
        loan_amount = c2.number_input("Loan Amount ($)", value=d.loan_amount, min_value=0.0, step=500.0)
        credit_limit = c3.number_input("Credit Limit ($)", value=d.credit_limit, min_value=0.0, step=500.0)
        c4, c5, c6 = st.columns(3)
        num_previous_loans = int(c4.number_input("Previous Loans", value=d.num_previous_loans, min_value=0, step=1))
        debt_to_income = c5.slider("Debt-to-Income Ratio", 0.0, 5.0, float(d.debt_to_income), 0.01)
        utilization_rate = c6.slider("Credit Utilisation", 0.0, 1.0, float(d.utilization_rate), 0.01)

    with st.expander("Transaction Activity", expanded=True):
        c1, c2, c3 = st.columns(3)
        tx_count_6m = int(c1.number_input("Tx Count (6m)", value=d.tx_count_6m, min_value=0, step=5))
        tx_count_24h = int(c2.number_input("Tx Count (24h)", value=d.tx_count_24h, min_value=0, step=1))
        tx_count_1h = int(c3.number_input("Tx Count (1h)", value=d.tx_count_1h, min_value=0, step=1))
        c4, c5, c6 = st.columns(3)
        tx_sum = c4.number_input("Total Tx Amount ($)", value=d.tx_sum, min_value=0.0, step=100.0)
        tx_mean = c5.number_input("Avg Tx Amount ($)", value=d.tx_mean, min_value=0.0, step=10.0)
        tx_max = c6.number_input("Largest Tx ($)", value=d.tx_max, min_value=0.0, step=50.0)
        c7, c8 = st.columns(2)
        avg_amount_24h = c7.number_input("Avg Amount (24h) ($)", value=d.avg_amount_24h, min_value=0.0, step=10.0)
        amount_zscore_vs_30d = c8.slider("Amount Z-Score vs 30-day", -5.0, 15.0, float(d.amount_zscore_vs_30d), 0.1)

    with st.expander("Behaviour & Device"):
        c1, c2, c3 = st.columns(3)
        device_change_flag = int(c1.checkbox("New Device Detected", value=bool(d.device_change_flag)))
        ip_change_flag = int(c2.checkbox("IP Address Change", value=bool(d.ip_change_flag)))
        kyc_completed_flag = int(c3.checkbox("KYC Completed", value=bool(d.kyc_completed_flag)))
        c4, c5, c6 = st.columns(3)
        device_change_rate = c4.slider("Device Change Rate", 0.0, 1.0, float(d.device_change_rate), 0.01)
        device_distinct_count = int(c5.number_input("Distinct Devices (30d)", value=d.device_distinct_count, min_value=1, step=1))
        platform_tenure_days = int(c6.number_input("Account Tenure (days)", value=d.platform_tenure_days, min_value=0, step=30))
        profile_drift_score = st.slider("Profile Drift Score", 0.0, 1.0, float(d.profile_drift_score), 0.01)

    with st.expander("Geolocation"):
        c1, c2 = st.columns(2)
        impossible_travel_flag = int(c1.checkbox("Impossible Travel Detected", value=bool(d.impossible_travel_flag)))
        geo_distance_from_last = c2.number_input("Distance from Last Location (km)", value=d.geo_distance_from_last, min_value=0.0, step=10.0)

    with st.expander("Identity & Risk"):
        c1, c2 = st.columns(2)
        identity_mismatch_score = c1.slider("Identity Mismatch Score", 0.0, 1.0, float(d.identity_mismatch_score), 0.01)
        synthetic_identity_score = c2.slider("Synthetic Identity Score", 0.0, 1.0, float(d.synthetic_identity_score), 0.01)

    with st.expander("Merchant & Payment"):
        c1, c2 = st.columns(2)
        merchant_category = c1.selectbox(
            "Merchant Category",
            MERCHANT_CATEGORIES,
            index=MERCHANT_CATEGORIES.index(d.merchant_category) if d.merchant_category in MERCHANT_CATEGORIES else 0,
        )
        merchant_risk_score = c2.slider("Merchant Risk Score", 0.0, 1.0, float(d.merchant_risk_score), 0.01)
        c3, c4, c5 = st.columns(3)
        split_transaction_pattern = int(c3.checkbox("Split Transaction Pattern", value=bool(d.split_transaction_pattern)))
        near_threshold_burst = int(c4.checkbox("Near-Threshold Burst", value=bool(d.near_threshold_burst)))
        retry_count_1h = int(c5.number_input("Payment Retries (1h)", value=d.retry_count_1h, min_value=0, step=1))

    with st.expander("Repayment"):
        c1, c2 = st.columns(2)
        repayment_score = c1.slider("Repayment Score", 0.0, 1.0, float(d.repayment_score), 0.01)
        delinquency_count = int(c2.number_input("Past Delinquencies", value=d.delinquency_count, min_value=0, step=1))

    return ObservationRecord(
        annual_income=annual_income,
        loan_amount=loan_amount,
        num_previous_loans=num_previous_loans,
        debt_to_income=debt_to_income,
        utilization_rate=utilization_rate,
        credit_limit=credit_limit,
        tx_count_6m=tx_count_6m,
        tx_count_24h=tx_count_24h,
        tx_count_1h=tx_count_1h,
        tx_sum=tx_sum,
        tx_mean=tx_mean,
        tx_max=tx_max,
        avg_amount_24h=avg_amount_24h,
        amount_zscore_vs_30d=amount_zscore_vs_30d,
        device_change_flag=device_change_flag,
        device_change_rate=device_change_rate,
        device_distinct_count=device_distinct_count,
        ip_change_flag=ip_change_flag,
        platform_tenure_days=platform_tenure_days,
        impossible_travel_flag=impossible_travel_flag,
        geo_distance_from_last=geo_distance_from_last,
        identity_mismatch_score=identity_mismatch_score,
        synthetic_identity_score=synthetic_identity_score,
        kyc_completed_flag=kyc_completed_flag,
        profile_drift_score=profile_drift_score,
        merchant_risk_score=merchant_risk_score,
        merchant_category=merchant_category,
        split_transaction_pattern=split_transaction_pattern,
        near_threshold_burst=near_threshold_burst,
        retry_count_1h=retry_count_1h,
        repayment_score=repayment_score,
        delinquency_count=delinquency_count,
    )


# ---------------------------------------------------------------------------
# Main tabs
# ---------------------------------------------------------------------------

def tab_detection(artifacts):
    st.subheader("Scenario")
    scenario_choice = st.radio(
        "Load a predefined scenario or enter values manually:",
        ["Manual"] + SCENARIO_NAMES,
        horizontal=True,
    )

    defaults = SCENARIOS.get(scenario_choice, SCENARIOS["Normal"]) if scenario_choice != "Manual" else ObservationRecord()

    st.subheader("Feature Inputs")
    record = build_record_from_ui(defaults)

    st.divider()
    run_clicked = st.button("Run Detection", type="primary", use_container_width=True)

    if run_clicked:
        val_warnings = record.validate()
        result = predict(record, artifacts, val_warnings)

        if not result.succeeded:
            st.error(f"**Inference Error:** {result.error}")
            return

        # --- Score panel ---
        col_score, col_label, col_cat, col_backend = st.columns(4)
        col_score.metric("Anomaly Score", f"{result.anomaly_score} / 100")

        label_color = "🔴" if result.is_anomaly else "🟢"
        col_label.metric("Label", f"{label_color} {result.label}")

        explanation = explain(record, result)
        col_cat.metric("Category", explanation.anomaly_category)
        col_backend.metric("Backend", result.inference_backend.upper())

        st.progress(result.anomaly_score / 100)

        if result.warnings:
            for w in result.warnings:
                st.warning(w)

        # --- Explanation panel ---
        st.subheader("Why this result?")
        st.info(explanation.summary)

        if explanation.factors:
            for i, factor in enumerate(explanation.factors, 1):
                with st.container():
                    st.markdown(
                        f"**{i}. {factor.display_name}** — {factor.deviation}  \n"
                        f"{factor.explanation}  \n"
                        f"*Observed: `{factor.observed_value:.4g}` · Baseline: `{factor.baseline_value:.4g}`*"
                    )
            st.divider()

        st.caption(f"Inference time: {result.inference_latency_ms:.1f} ms")


def tab_data_explorer():
    st.subheader("Synthetic Demo Data")
    st.info("All data shown here is **synthetic and artificially generated**. It does not represent real customers, transactions, or financial records.")

    from amalia.settings import DATA_DIR
    events_path = DATA_DIR / "anomaly_events.parquet"
    labels_path = DATA_DIR / "anomaly_labels.parquet"

    if not events_path.exists() or not labels_path.exists():
        st.warning(
            "Synthetic demo data files are not present. "
            "Run `python scripts/generate_demo_data.py` to create them."
        )
        return

    try:
        import pandas as pd
        events = pd.read_parquet(events_path)
        labels = pd.read_parquet(labels_path)
    except Exception as exc:
        st.error(f"Could not load demo data: {exc}")
        return

    label_filter = st.radio("Filter by label:", ["All", "Normal", "Anomaly"], horizontal=True)
    if label_filter != "All" and "is_anomaly" in labels.columns:
        is_anom = label_filter == "Anomaly"
        mask = labels["is_anomaly"] == is_anom
        events = events[mask.values[:len(events)]]
        labels = labels[mask]

    st.markdown(f"**{len(events)} rows** · Events")
    st.dataframe(events.head(200), use_container_width=True)

    st.markdown(f"**{len(labels)} rows** · Labels")
    st.dataframe(labels.head(200), use_container_width=True)

    st.divider()
    st.markdown("**Summary statistics — events**")
    st.dataframe(events.describe(), use_container_width=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    artifacts = get_artifacts()
    render_sidebar(artifacts)

    if not artifacts.ready:
        st.error(
            "**Model artifacts could not be loaded.**\n\n"
            f"{artifacts.load_error}\n\n"
            "**Developer hint:** Ensure `models/anomaly.onnx` and/or "
            "`models/anomaly_pipeline.pkl` are present in the repository root's `models/` directory."
        )
        st.stop()

    st.title("Amalia — Finance Anomaly Detection")
    st.caption("Public ML demo · Legacy model artifacts · Synthetic data only")

    tab1, tab2 = st.tabs(["Detection", "Data Explorer"])

    with tab1:
        tab_detection(artifacts)

    with tab2:
        tab_data_explorer()


if __name__ == "__main__":
    main()
