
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

RUNS_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "open_meteo_training"
    / "pipeline_runs"
)


st.set_page_config(
    page_title="Automated MLOps Monitoring",
    page_icon="🌦️",
    layout="wide"
)



# --------------------------------------------------
# FINAL DASHBOARD STYLING
# --------------------------------------------------

st.markdown("""
<style>

/* Main dashboard spacing */
.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
    padding-left: 2.5rem;
    padding-right: 2.5rem;
}

/* Headings */
h1 {
    font-size: 2.3rem !important;
    font-weight: 750 !important;
    letter-spacing: -0.8px;
}

h2 {
    font-size: 1.7rem !important;
    font-weight: 700 !important;
}

h3 {
    font-size: 1.25rem !important;
    font-weight: 650 !important;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 18px 20px;
    min-height: 115px;
}

div[data-testid="stMetricLabel"] {
    color: #64748b;
}

div[data-testid="stMetricValue"] {
    font-size: 1.8rem;
    font-weight: 700;
}

/* Buttons */
.stButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"] {
    background: #c2384b;
    border: none;
    border-radius: 10px;
    font-weight: 600;
}

.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover {
    background: #a92d40;
}

/* Data tables */
div[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
}

/* Form containers */
div[data-testid="stForm"] {
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 20px;
}

/* Responsive layout */
@media (max-width: 768px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }

    h1 {
        font-size: 1.7rem !important;
    }
}

/* Dark mode compatibility */
@media (prefers-color-scheme: dark) {
    div[data-testid="stMetric"] {
        background: #1e293b;
        border-color: #334155;
    }

    div[data-testid="stMetricLabel"] {
        color: #cbd5e1;
    }
}

</style>
""", unsafe_allow_html=True)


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
@st.dialog("🤖 MLOps AI Copilot", width="small")
def open_copilot():
    if "copilot_messages" not in st.session_state:
        st.session_state["copilot_messages"] = []
    st.caption(
        "Ask about model decisions, feature drift, "
        "SHAP analysis, incidents and recommended actions."
    )

    chat_area = st.container(height=200)

    if not st.session_state["copilot_messages"]:
        with chat_area:
            st.info(
            "Hi! I'm your MLOps AI Copilot. "
            "Ask me about drift, model decisions, "
            "SHAP analysis or incidents."
        )

    with chat_area:
        for message in st.session_state["copilot_messages"]:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

                if message.get("mode"):
                    st.caption(
                        f"Response mode: {message['mode']}"
                    )

                if message.get("sources"):
                    with st.expander("View retrieved sources"):
                        for source in message["sources"]:
                            if isinstance(source, dict):
                                st.write(
                                    f"**[{source.get('reference', '')}] "
                                    f"{source.get('title', 'Source')}**"
                                )
                                st.caption(source.get("source", ""))
                            else:
                                st.write(source)

    with st.form("copilot_dialog_form", clear_on_submit=True):
        question = st.text_input(
            "Your question",
            placeholder="Ask your MLOps Copilot..."
        )
        submitted = st.form_submit_button("Send", type="primary", use_container_width=True)

    if submitted and question.strip():
        st.session_state["copilot_messages"].append({
            "role": "user",
            "content": question
        })

        with st.spinner("Analyzing monitoring reports..."):
            try:
                response = requests.post(
                    f"{API_URL}/ai-assistant/chat",
                    json={
                        "question": question,
                        "run_id": run_id
                    },
                    timeout=240
                )
                response.raise_for_status()
                result = response.json()

                st.session_state["copilot_messages"].append({
                    "role": "assistant",
                    "content": result.get(
                        "answer", "No answer was returned."
                    ),
                    "mode": result.get("mode", "Unknown"),
                    "sources": result.get("sources", [])
                })

            except requests.RequestException as error:
                st.session_state["copilot_messages"].append({
                    "role": "assistant",
                    "content": f"Unable to contact Copilot: {error}"
                })

        st.rerun(scope="fragment")

    if st.session_state["copilot_messages"]:
        if st.button("Clear Chat", key="clear_copilot_dialog"):
            st.session_state["copilot_messages"] = []
            st.rerun(scope="fragment")


# 3. DASHBOARD HEADER
# --------------------------------------------------

st.title("🌦️ Automated MLOps Monitoring Dashboard")

st.caption(
    "Weather prediction model monitoring, "
    "data drift detection and incident analysis."
)

st.divider()

# ------------------------------------------
# DASHBOARD NAVIGATION
# ------------------------------------------

selected_page = st.segmented_control(
    "Dashboard Navigation",
    options=[
        "Overview",
        "Drift Analysis",
        "Rain Predictions",
        "Drift Simulator",
        "Incident Manager"
    ],
    default="Overview",
    selection_mode="single",
    label_visibility="collapsed",
    key="dashboard_navigation"
)

# ------------------------------------------
# AI COPILOT LAUNCHER
# ------------------------------------------

nav_space, chatbot_column = st.columns([12, 1])

with chatbot_column:
    if st.button(
        "🤖",
        key="open_copilot_button",
        help="Ask MLOps AI Copilot",
        type="primary"
    ):
        open_copilot()

# ------------------------------------------
# SHARED PIPELINE DATA
# Available to all dashboard sections
# ------------------------------------------

payload = load_latest_payload()

if payload is None:
    st.error("No valid archived pipeline payload found.")
    st.stop()

run_id = payload.get("run_id", "Not available")
generated_at = payload.get("generated_at", "Not available")

model = payload.get("model", {})
batch = payload.get("batch", {})
monitoring = payload.get("monitoring", {})
decision = payload.get("decision", {})
diagnosis = payload.get("diagnosis", {})

feature_metrics = payload.get("feature_metrics", {})
# --------------------------------------------------

if selected_page == "Overview":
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

if selected_page == "Overview":
    # 5. LATEST PIPELINE RUN
    # --------------------------------------------------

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

if selected_page == "Overview":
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

    drift_status = monitoring.get("psi_status")

    if not drift_status:
        drift_status = (
            "High Drift"
            if max_psi >= 0.25
            else "Low Drift"
            if max_psi >= 0.1
            else "No Drift"
        )

    col4.metric("Drift Status", drift_status)


    # --------------------------------------------------

if selected_page == "Drift Analysis":
    # 7. FEATURE-LEVEL DRIFT ANALYSIS
    # --------------------------------------------------

    st.divider()
    st.header("Feature-Level Drift Analysis")

    feature_details = diagnosis.get("feature_details", [])

    if isinstance(feature_details, dict):
        feature_details = [
            {"feature": name, **details}
            for name, details in feature_details.items()
            if isinstance(details, dict)
        ]

    # New Open-Meteo payload fallback
    if not feature_details:

        feature_evidence = payload.get("feature_evidence", [])
        metrics = payload.get("feature_metrics", {})

        if isinstance(feature_evidence, dict):
            feature_evidence = [
                {"feature": name, **details}
                for name, details in feature_evidence.items()
                if isinstance(details, dict)
            ]

        feature_details = []

        for evidence in feature_evidence:
            if not isinstance(evidence, dict):
                continue

            name = evidence.get("feature")
            values = metrics.get(name, {})

            if not isinstance(values, dict):
                values = {}

            feature_details.append({
                "feature": name,
                "psi": values.get("psi"),
                "ks_pvalue": values.get("ks_pvalue"),
                "drift_status": values.get(
                    "status",
                    values.get("severity", "Not available")
                ),
                "evidently_drift": evidence.get(
                    "evidently_drift"
                ),
                "confirmed_drift": evidence.get(
                    "confirmed_drift"
                ),
                "mean_abs_shap": evidence.get(
                    "mean_abs_shap"
                ),
                "priority": evidence.get(
                    "priority", "Not available"
                )
            })

    if feature_details:

        feature_df = pd.DataFrame(feature_details)

        feature_df = feature_df.rename(columns={
            "feature": "Feature",
            "psi": "PSI",
            "ks_pvalue": "KS P-Value",
            "drift_status": "Drift Status",
            "evidently_drift": "Evidently Drift",
            "confirmed_drift": "Confirmed Drift",
            "mean_abs_shap": "Mean Absolute SHAP",
            "priority": "Priority"
        })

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
        st.info("Feature-level diagnosis is not available.")


    # --------------------------------------------------

if selected_page == "Drift Analysis":
    # 8. MODEL DECISION
    # --------------------------------------------------

    st.divider()
    st.header("Model Decision")

    decision_name = decision.get("decision", "Not available")

    st.subheader(str(decision_name).upper())

    st.write(
        f"**Confidence:** "
        f"{decision.get('confidence', 'Not available')}"
    )

    st.write(
        f"**Recommended Action:** "
        f"{decision.get('action', 'Not available')}"
    )

    # Support legacy and new Open-Meteo payloads

    # Read confirmed drift features from diagnosis
    confirmed_features = diagnosis.get(
        "confirmed_drift_features",
        decision.get("confirmed_drift_features", [])
    )

    # Read manual review features from diagnosis
    conflicting_features = decision.get(
        "conflicting_features",
        diagnosis.get("manual_review_features", [])
    )

    if not isinstance(confirmed_features, list):
        confirmed_features = []

    if not isinstance(conflicting_features, list):
        conflicting_features = []

    st.markdown("**Confirmed Drift Features:**")

    if confirmed_features:
        for item in confirmed_features:
            if isinstance(item, dict):
                st.write(
                    f"- {item.get('feature', 'Unknown')} "
                    f"({item.get('severity', 'Not available')})"
                )
            else:
                st.write(f"- {item}")
    else:
        st.write("None reported")

    st.markdown("**Manual Review / Conflicting Features:**")

    if conflicting_features:
        st.write(", ".join(str(x) for x in conflicting_features))
    else:
        st.write("None reported")



    # --------------------------------------------------

if selected_page == "Rain Predictions":
    # RAINFALL PREDICTIONS
    # --------------------------------------------------

    st.divider()
    st.header("Rainfall Predictions")

    st.caption(
        "Station-wise RainTomorrow predictions "
        "generated by the Open-Meteo XGBoost model."
    )

    prediction_data = api_get("predictions/latest")

    if prediction_data:

        predictions = prediction_data.get("predictions", [])

        if predictions:

            pred_df = pd.DataFrame(predictions)

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Total Predictions",
                len(pred_df)
            )

            c2.metric(
                "Predicted Rainy Cases",
                prediction_data.get(
                    "predicted_rainy_cases", 0
                )
            )

            c3.metric(
                "Stations",
                pred_df["station_name"].nunique()
            )

            selected_station = st.selectbox(
                "Select Weather Station",
                sorted(pred_df["station_name"].unique()),
                key="prediction_station"
            )

            filtered = pred_df[
                pred_df["station_name"] == selected_station
            ].copy()

            filtered["rain_probability_pct"] = (
                filtered["rain_probability"] * 100
            )

            st.subheader("Station Predictions")

            st.dataframe(
                filtered[
                    [
                        "observation_date",
                        "target_date",
                        "predicted_rain_tomorrow",
                        "rain_probability_pct"
                    ]
                ].rename(columns={
                    "observation_date": "Observation Date",
                    "target_date": "Prediction Date",
                    "predicted_rain_tomorrow": "Rain Tomorrow (0/1)",
                    "rain_probability_pct": "Rain Probability (%)"
                }),
                width="stretch",
                hide_index=True
            )

            st.subheader("Rain Probability Trend")

            chart_df = filtered[
                ["target_date", "rain_probability_pct"]
            ].set_index("target_date")

            st.line_chart(chart_df)

            st.caption(
                f"Prediction Run: {prediction_data.get('run_id', 'N/A')}"
            )

        else:
            st.info("No prediction records available.")

    else:
        st.warning("Rainfall prediction API is unavailable.")



    # --------------------------------------------------

if selected_page == "Drift Simulator":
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

if selected_page == "Drift Simulator":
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

if selected_page == "Incident Manager":
    # INCIDENT MANAGER
    # --------------------------------------------------

    st.divider()
    st.header("🚨 Incident Manager")

    st.caption(
        "View and investigate incidents generated from "
        "the automated MLOps monitoring pipeline."
    )

    try:
        incident_response = requests.get(
            f"{API_URL}/incidents",
            timeout=15
        )

        if incident_response.status_code == 200:

            incident_data = incident_response.json()
            incidents = incident_data.get("incidents", [])

            st.metric(
                "Total Incidents",
                incident_data.get("total_incidents", len(incidents))
            )

            if incidents:

                st.subheader("Incident Records")

                for incident in incidents:

                    incident_id = incident.get("incident_id", "N/A")
                    severity = incident.get("severity", "N/A")
                    status = incident.get("status", "N/A")

                    with st.expander(
                        f"{incident_id} | {severity} | {status}"
                    ):

                        col1, col2, col3 = st.columns(3)

                        col1.metric(
                            "Severity",
                            severity
                        )

                        col2.metric(
                            "Status",
                            status
                        )

                        col3.metric(
                            "Confidence",
                            incident.get("confidence", "N/A")
                        )

                        st.write(
                            "**Incident Type:**",
                            incident.get("incident_type", "N/A")
                        )

                        st.write(
                            "**Monitoring Decision:**",
                            incident.get("monitoring_decision", "N/A")
                        )

                        st.write(
                            "**Recommended Action:**",
                            incident.get("recommended_action", "N/A")
                        )

                        st.write(
                            "**Affected Features:**",
                            ", ".join(incident.get("affected_features", [])) or "None"
                        )

                        st.write(
                            "**Conflicting Features:**",
                            ", ".join(incident.get("conflicting_features", [])) or "None"
                        )

                        st.write(
                            "**Data Source:**",
                            incident.get("data_source", "N/A")
                        )

                        st.write(
                            "**Created At:**",
                            incident.get("created_at", "N/A")
                        )

                        st.info(
                            incident.get("note", "No additional notes.")
                        )

            else:
                st.success("No incidents found. Your monitoring system has no recorded incidents.")

        else:
            st.error(
                f"Incident API returned HTTP {incident_response.status_code}"
            )

    except requests.exceptions.RequestException as error:
        st.error(f"Could not connect to Incident Manager API: {error}")




    # --------------------------------------------------

# 11. GEMINI AI COPILOT - SIDE PANEL
# --------------------------------------------------

if "copilot_messages" not in st.session_state:
    st.session_state["copilot_messages"] = []






# --------------------------------------------------
# 12. SYSTEM INFORMATION
# --------------------------------------------------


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
