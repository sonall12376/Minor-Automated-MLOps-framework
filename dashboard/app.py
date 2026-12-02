
import os
import json
from pathlib import Path

import requests
import pandas as pd
import streamlit as st


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

API_URL = os.getenv(
    "MINOR_API_URL",
    "http://127.0.0.1:8000/api/v1"
).rstrip("/")

API_ROOT = API_URL.replace("/api/v1", "")

RUNS_DIR = PROJECT_ROOT / "artifacts" / "pipeline_runs"


st.set_page_config(
    page_title="Automated MLOps Monitoring",
    page_icon="🌦️",
    layout="wide"
)


# --------------------------------------------------
# 2. API HELPERS
# --------------------------------------------------

def api_get(path):
    try:
        response = requests.get(
            f"{API_URL}/{path}",
            timeout=15
        )
        response.raise_for_status()
        return response.json()

    except requests.RequestException as error:
        st.warning(f"API request failed: {error}")
        return None


def load_latest_payload():

    if not RUNS_DIR.exists():
        return None

    payload_files = sorted(
        RUNS_DIR.glob("*/backend_payload.json"),
        key=lambda file: file.stat().st_mtime,
        reverse=True
    )

    if not payload_files:
        return None

    # Try the newest file first.
    # If it is corrupted, try the next archived file.

    for payload_file in payload_files:

        try:
            with open(
                payload_file,
                "r",
                encoding="utf-8"
            ) as file:

                payload = json.load(file)

            if isinstance(payload, dict):
                return payload

        except (OSError, json.JSONDecodeError) as error:
            st.warning(
                f"Skipping invalid payload: "
                f"{payload_file.parent.name}"
            )

    st.error(
        "No valid backend_payload.json file was found."
    )

    return None


# --------------------------------------------------
# 3. DASHBOARD HEADER
# --------------------------------------------------

st.title("🌦️ Automated MLOps Monitoring Dashboard")

st.caption(
    "Weather prediction model monitoring, "
    "data drift detection and incident analysis."
)

st.divider()


# --------------------------------------------------
# 4. SYSTEM STATUS
# --------------------------------------------------

st.subheader("System Status")

try:

    health_response = requests.get(
        f"{API_ROOT}/health",
        timeout=5
    )

    health_response.raise_for_status()

    health_data = health_response.json()

    col1, col2 = st.columns(2)

    col1.metric(
        "API Status",
        health_data.get(
            "status",
            "Unknown"
        ).upper()
    )

    col2.metric(
        "Database",
        health_data.get(
            "database",
            "Unknown"
        ).upper()
    )

except requests.RequestException:

    st.error(
        "Backend is not reachable. "
        "Please start FastAPI on port 8000."
    )


# --------------------------------------------------
# 5. LATEST PIPELINE RUN
# --------------------------------------------------

payload = load_latest_payload()

st.divider()
st.header("Latest Pipeline Run")

if payload is None:

    st.warning(
        "No valid archived pipeline payload found. "
        "Please check artifacts/pipeline_runs."
    )

    st.stop()


run_id = payload.get(
    "run_id",
    "Not available"
)

generated_at = payload.get(
    "generated_at",
    "Not available"
)

model = payload.get("model", {})
batch = payload.get("batch", {})
monitoring = payload.get("monitoring", {})
decision = payload.get("decision", {})
diagnosis = payload.get("diagnosis", {})

st.write(f"**Run ID:** `{run_id}`")

st.write(
    f"**Generated At:** {generated_at}"
)

st.write(
    f"**Data Source:** "
    f"{payload.get('data_source', 'Not available')}"
)

st.write(
    f"**Model:** "
    f"{model.get('name', 'Not available')}"
)

st.write(
    f"**Purpose:** "
    f"{model.get('purpose', 'Not available')}"
)


# --------------------------------------------------
# 6. MONITORING OVERVIEW
# --------------------------------------------------

st.divider()
st.header("Monitoring Overview")

col1, col2, col3, col4 = st.columns(4)

production_records = monitoring.get(
    "production_records",
    batch.get("production_records", "N/A")
)

reference_records = monitoring.get(
    "reference_records",
    batch.get("reference_records", "N/A")
)

col1.metric(
    "Production Records",
    production_records
)

col2.metric(
    "Reference Records",
    reference_records
)


# feature_metrics is a dictionary in your payload.

feature_metrics = payload.get(
    "feature_metrics",
    {}
)

if not isinstance(feature_metrics, dict):
    feature_metrics = {}

psi_values = [
    item.get("psi", 0)
    for item in feature_metrics.values()
    if isinstance(item, dict)
    and isinstance(item.get("psi"), (int, float))
]

max_psi = max(psi_values, default=0)

col3.metric(
    "Maximum PSI",
    f"{max_psi:.4f}"
)

col4.metric(
    "Drift Status",
    monitoring.get(
        "psi_status",
        "Not available"
    )
)


# --------------------------------------------------
# 7. FEATURE-LEVEL DRIFT ANALYSIS
# --------------------------------------------------

st.divider()
st.header("Feature-Level Drift Analysis")

feature_details = diagnosis.get(
    "feature_details",
    []
)

# Support dictionary or list format.

if isinstance(feature_details, dict):

    feature_details = [
        {
            "feature": name,
            **details
        }
        for name, details in feature_details.items()
        if isinstance(details, dict)
    ]


if feature_details:

    feature_df = pd.DataFrame(feature_details)

    # Rename actual JSON fields for dashboard display.

    feature_df = feature_df.rename(
        columns={
            "feature": "Feature",
            "psi": "PSI",
            "ks_pvalue": "KS P-Value",
            "drift_status": "Drift Status",
            "evidently_drift": "Evidently Drift",
            "confirmed_drift": "Confirmed Drift",
            "mean_abs_shap": "Mean Absolute SHAP",
            "priority": "Priority"
        }
    )

    preferred_columns = [
        "Feature",
        "PSI",
        "KS P-Value",
        "Drift Status",
        "Evidently Drift",
        "Confirmed Drift",
        "Mean Absolute SHAP",
        "Priority"
    ]

    available_columns = [
        column
        for column in preferred_columns
        if column in feature_df.columns
    ]

    st.dataframe(
        feature_df[available_columns],
        width="stretch",
        hide_index=True
    )

else:

    st.info(
        "Feature-level diagnosis is not available."
    )


# --------------------------------------------------
# 8. MODEL DECISION
# --------------------------------------------------

st.divider()
st.header("Model Decision")

decision_name = decision.get(
    "decision",
    "Not available"
)

st.subheader(decision_name.upper())

st.write(
    f"**Confidence:** "
    f"{decision.get('confidence', 'Not available')}"
)

st.write(
    f"**Recommended Action:** "
    f"{decision.get('action', 'Not available')}"
)


# Confirmed drift features

st.write("**Confirmed Drift Features:**")

confirmed_features = decision.get(
    "confirmed_drift_features",
    []
)

if confirmed_features:

    for item in confirmed_features:

        if isinstance(item, dict):

            st.write(
                f"- {item.get('feature', 'Unknown')} — "
                f"{item.get('severity', 'Not available')}"
            )

        else:

            st.write(f"- {item}")

else:

    st.write("None reported")


# Conflicting features

conflicting_features = decision.get(
    "conflicting_features",
    []
)

if not isinstance(conflicting_features, list):
    conflicting_features = []

st.write(
    "**Conflicting Features:** "
    + (
        ", ".join(conflicting_features)
        if conflicting_features
        else "None reported"
    )
)


# --------------------------------------------------
# 9. DRIFT SIMULATOR
# --------------------------------------------------

st.divider()
st.header("Drift Simulator")

st.caption(
    "Test how controlled temperature changes affect "
    "the drift detection system."
)

st.warning(
    "SIMULATION ONLY: Results are synthetic. "
    "They are not real production monitoring results "
    "and are not saved as production batches."
)


with st.form("drift_simulation_form"):

    feature = st.selectbox(
        "Select Temperature Feature",
        [
            "avg_temp",
            "min_temp",
            "max_temp"
        ]
    )

    shift = st.slider(
        "Temperature Shift (°C)",
        min_value=-10.0,
        max_value=10.0,
        value=3.0,
        step=0.5
    )

    sample_size = st.number_input(
        "Sample Size",
        min_value=100,
        max_value=5000,
        value=500,
        step=100
    )

    run_simulation = st.form_submit_button(
        "Run Drift Simulation",
        type="primary"
    )


if run_simulation:

    request_payload = {
        "feature": feature,
        "shift": shift,
        "sample_size": int(sample_size)
    }

    try:

        response = requests.post(
            f"{API_URL}/simulate-drift",
            json=request_payload,
            timeout=60
        )

        response.raise_for_status()

        st.session_state["simulation_result"] = (
            response.json()
        )

    except requests.RequestException as error:

        st.error(
            f"Simulation failed: {error}"
        )

        if error.response is not None:
            st.code(error.response.text)


# --------------------------------------------------
# 10. SIMULATION RESULTS
# --------------------------------------------------

simulation_result = st.session_state.get(
    "simulation_result"
)

if simulation_result:

    st.subheader("Simulation Results")

    st.info(
        "SIMULATED RESULT — NOT PRODUCTION DATA"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "PSI Score",
        simulation_result.get("psi", "N/A")
    )

    col2.metric(
        "KS Statistic",
        simulation_result.get("ks_statistic", "N/A")
    )

    col3.metric(
        "KS P-Value",
        simulation_result.get("ks_pvalue", "N/A")
    )

    col4.metric(
        "Drift Severity",
        simulation_result.get("severity", "N/A")
    )

    st.write(
        f"**Feature:** "
        f"{simulation_result.get('feature', 'N/A')}"
    )

    st.write(
        f"**Temperature Shift:** "
        f"{simulation_result.get('shift_celsius', 'N/A')} °C"
    )

    st.write(
        f"**Simulation ID:** "
        f"`{simulation_result.get('simulation_id', 'N/A')}`"
    )

    st.success(
        "Simulation completed successfully."
    )

    st.caption(
        simulation_result.get("note", "")
    )


# --------------------------------------------------
# 11. SYSTEM INFORMATION
# --------------------------------------------------

st.divider()
st.header("System Information")

st.write("**Backend:** FastAPI")

st.write("**Database:** Supabase PostgreSQL")

st.write("**Frontend:** Streamlit")

st.write("**Model:** XGBoost")

st.write("**Monitoring:** PSI, KS Test and Evidently")

st.caption(
    "Data drift indicates a change in input data "
    "distribution. It does not by itself prove "
    "a decrease in model accuracy."
)
