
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
# PRESENTATION-READY DESIGN SYSTEM
# --------------------------------------------------
st.markdown("""

<style>
/* =========================================
   MLOPS INTELLIGENCE - FINAL LIGHT THEME
   ========================================= */

:root {
    --bg: #F4F8FC;
    --surface: #FFFFFF;
    --text: #18354D;
    --muted: #52677D;
    --border: #DFE8F1;
    --primary: #087F8C;
    --primary-hover: #066975;
}

/* MAIN PAGE */
html,
body,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: var(--bg) !important;
    color: var(--text) !important;
}

[data-testid="stHeader"] {
    background: rgba(244, 248, 252, 0.97) !important;
}

.block-container {
    max-width: 1420px !important;
    padding: 1.6rem 2.3rem 4rem !important;
}

/* TYPOGRAPHY */
h1, h2, h3 {
    color: var(--text) !important;
    font-family: Inter, system-ui, sans-serif !important;
    letter-spacing: -0.025em !important;
}

h1 {
    font-size: clamp(1.9rem, 2.8vw, 2.55rem) !important;
    font-weight: 750 !important;
}

h2 {
    font-size: 1.55rem !important;
    font-weight: 720 !important;
}

h3 {
    font-size: 1.18rem !important;
    font-weight: 680 !important;
}

/* Normal text only - don't override button labels */
[data-testid="stMarkdownContainer"] > p,
[data-testid="stCaptionContainer"] {
    color: var(--muted) !important;
}

hr {
    border-color: var(--border) !important;
    margin: 1.2rem 0 !important;
}

/* METRIC CARDS */
[data-testid="stMetric"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
    padding: 1.15rem 1.25rem !important;
    min-height: 116px !important;
    box-shadow: 0 5px 20px rgba(35, 72, 105, 0.05) !important;
}

[data-testid="stMetricLabel"] * {
    color: #61778C !important;
    font-weight: 600 !important;
}

[data-testid="stMetricValue"] * {
    color: #173C55 !important;
    font-size: clamp(1.2rem, 1.9vw, 1.85rem) !important;
    font-weight: 750 !important;
}

/* FORMS AND TABLES */
[data-testid="stForm"] {
    background: #FFFFFF !important;
    border: 1px solid var(--border) !important;
    border-radius: 15px !important;
    padding: 1rem !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--border) !important;
    border-radius: 13px !important;
    overflow: hidden;
}

[data-testid="stExpander"] {
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
}

/* PRIMARY BUTTONS - WHITE TEXT */
.stButton button[kind="primary"],
.stFormSubmitButton button[kind="primary"],
[data-testid="stFormSubmitButton"] button[kind="primary"] {
    background: var(--primary) !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    border: 1px solid var(--primary) !important;
    border-radius: 11px !important;
    font-weight: 700 !important;
    opacity: 1 !important;
    box-shadow: 0 4px 14px rgba(8, 127, 140, 0.15) !important;
}

.stButton button[kind="primary"] *,
.stFormSubmitButton button[kind="primary"] *,
[data-testid="stFormSubmitButton"] button[kind="primary"] * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    opacity: 1 !important;
}

.stButton button[kind="primary"]:hover,
.stFormSubmitButton button[kind="primary"]:hover {
    background: var(--primary-hover) !important;
    border-color: var(--primary-hover) !important;
}

/* SECONDARY BUTTONS */
.stButton button[kind="secondary"],
.stFormSubmitButton button[kind="secondary"] {
    background: #E5F3F5 !important;
    color: #075D68 !important;
    border: 1px solid #B7DDE2 !important;
    border-radius: 10px !important;
    font-weight: 650 !important;
}

.stButton button[kind="secondary"] *,
.stFormSubmitButton button[kind="secondary"] * {
    color: #075D68 !important;
    -webkit-text-fill-color: #075D68 !important;
}

.stButton button[kind="secondary"]:hover,
.stFormSubmitButton button[kind="secondary"]:hover {
    background: #D2EBEE !important;
}

/* DISABLED BUTTONS */
button:disabled {
    opacity: 0.7 !important;
    cursor: not-allowed !important;
}

/* NAVIGATION */
[data-testid="stSegmentedControl"] {
    background: #EAF2F8 !important;
    border: 1px solid var(--border) !important;
    border-radius: 13px !important;
    padding: 5px !important;
    max-width: 100%;
}

[data-testid="stSegmentedControl"] button {
    background: transparent !important;
    color: #456179 !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
}

[data-testid="stSegmentedControl"] button * {
    color: inherit !important;
    -webkit-text-fill-color: currentColor !important;
}

[data-testid="stSegmentedControl"] button[aria-checked="true"],
[data-testid="stSegmentedControl"] button[aria-pressed="true"] {
    background: #FFFFFF !important;
    color: var(--primary) !important;
    box-shadow: 0 2px 7px rgba(27, 73, 96, 0.1) !important;
}

/* ALERTS AND WARNINGS */
[data-testid="stAlert"] {
    border-radius: 12px !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span {
    color: #334155 !important;
    -webkit-text-fill-color: #334155 !important;
    opacity: 1 !important;
}

[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {
    background: #FFF7E6 !important;
    border: 1px solid #F3D28B !important;
}

/* INPUT FIELDS */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input {
    background: #FFFFFF !important;
    color: #20334B !important;
    border: 1px solid #CBD9E6 !important;
    border-radius: 9px !important;
}

input::placeholder {
    color: #74879B !important;
    opacity: 1 !important;
}

/* =========================================
   FLOATING AI CHAT LAUNCHER
   ========================================= */

.st-key-open_copilot_button {
    position: fixed !important;
    right: 25px !important;
    bottom: 25px !important;
    z-index: 999 !important;
    width: auto !important;
}

.st-key-open_copilot_button button {
    background: var(--primary) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 16px !important;
    padding: 0.8rem 1rem !important;
    min-height: 54px !important;
    width: auto !important;
    box-shadow: 0 8px 24px rgba(8, 127, 140, 0.25) !important;
}

.st-key-open_copilot_button button *,
.st-key-open_copilot_button button svg {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    stroke: currentColor;
}

.st-key-open_copilot_button button:hover {
    background: var(--primary-hover) !important;
}

/* =========================================
   RIGHT-SIDE COPILOT PANEL
   ========================================= */

[data-testid="stDialog"] {
    display: flex !important;
    justify-content: flex-end !important;
    align-items: stretch !important;
    padding: 0 !important;
}

[data-testid="stDialog"] [role="dialog"] {
    position: relative !important;
    inset: auto !important;
    transform: none !important;

    width: min(470px, 100vw) !important;
    min-width: 0 !important;
    max-width: 100vw !important;

    height: 100dvh !important;
    max-height: 100dvh !important;

    margin: 0 !important;
    padding: 0 !important;

    border-radius: 18px 0 0 18px !important;
    background: #FFFFFF !important;
    color: var(--text) !important;

    border: none !important;
    box-shadow: -12px 0 32px rgba(25, 55, 85, 0.16) !important;

    overflow-y: auto !important;
}

[data-testid="stDialog"] [role="dialog"] > div {
    background: #FFFFFF !important;
    max-width: 100% !important;
}

[data-testid="stDialog"] [role="dialog"] h1,
[data-testid="stDialog"] [role="dialog"] h2,
[data-testid="stDialog"] [role="dialog"] h3 {
    color: var(--text) !important;
}

[data-testid="stDialog"] [role="dialog"] p,
[data-testid="stDialog"] [role="dialog"] label {
    color: var(--muted) !important;
}

[data-testid="stDialog"] [data-testid="stForm"] {
    background: #F8FBFE !important;
    border: 1px solid var(--border) !important;
}

/* COPILOT SEND BUTTON */
[data-testid="stDialog"] [data-testid="stFormSubmitButton"] button:not(:disabled) {
    background: var(--primary) !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    border: none !important;
}

[data-testid="stDialog"] [data-testid="stFormSubmitButton"] button:not(:disabled) * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

[data-testid="stDialog"] [data-testid="stFormSubmitButton"] button:disabled {
    background: #CBDDE3 !important;
    color: #52677D !important;
    -webkit-text-fill-color: #52677D !important;
}

/* CHAT MESSAGES */
[data-testid="stChatMessage"] {
    border-radius: 12px !important;
}

/* RESPONSIVE DESIGN */
@media (max-width: 760px) {
    .block-container {
        padding: 1rem 0.85rem 4rem !important;
    }

    .st-key-open_copilot_button {
        right: 14px !important;
        bottom: 16px !important;
    }

    [data-testid="stDialog"] [role="dialog"] {
        width: 100vw !important;
        border-radius: 0 !important;
    }
}
/* Simulator submit button — readable regardless of primary theme */
[data-testid="stFormSubmitButton"] button {
    background-color: #E0F2F1 !important;
    border: 2px solid #087F8C !important;
    border-radius: 10px !important;
    color: #064E56 !important;
    -webkit-text-fill-color: #064E56 !important;
    font-weight: 700 !important;
}

[data-testid="stFormSubmitButton"] button *,
[data-testid="stFormSubmitButton"] button p {
    color: #064E56 !important;
    -webkit-text-fill-color: #064E56 !important;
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
@st.dialog("✨ MLOps AI Copilot", width="small")
def open_copilot():
    if "copilot_messages" not in st.session_state:
        st.session_state["copilot_messages"] = []
    st.caption(
        "Ask about model decisions, feature drift, "
        "SHAP analysis, incidents and recommended actions."
    )


    if not st.session_state["copilot_messages"]:
        st.info("Hi! I'm your MLOps AI Copilot. Ask me about drift, model decisions, SHAP analysis or incidents.")

    chat_area = st.container(height=180) if st.session_state["copilot_messages"] else st.container()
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
    placeholder="💬 Type your question here...",
    label_visibility="collapsed"
)
        submitted = st.form_submit_button("Send message", type="primary", use_container_width=True, disabled=not question.strip())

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
                        "run_id": st.session_state.get("active_monitoring_run_id")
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

st.markdown("<div style='font-size:.76rem;letter-spacing:.16em;color:#168f98;font-weight:800;margin-bottom:.5rem'>● MODEL OPERATIONS / INTELLIGENCE</div>", unsafe_allow_html=True)
st.title("🌦️ MLOps Intelligence Center")
st.caption("Open-Meteo weather prediction  •  XGBoost  •  Drift monitoring  •  AI incident analysis")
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
# SHARED PIPELINE DATA
# Available to all dashboard sections
# ------------------------------------------

payload = load_latest_payload()

if payload is None:
    st.error("No valid archived pipeline payload found.")
    st.stop()

run_id = payload.get("run_id", "Not available")
st.session_state["active_monitoring_run_id"] = run_id
generated_at = payload.get("generated_at", "Not available")

model = payload.get("model", {})
batch = payload.get("batch", {})
monitoring = payload.get("monitoring", {})
decision = payload.get("decision", {})
diagnosis = payload.get("diagnosis", {})

feature_metrics = payload.get("feature_metrics", {})

# ------------------------------------------
# AI COPILOT LAUNCHER
# ------------------------------------------

nav_space, chatbot_column = st.columns([12, 1])

with chatbot_column:
    if st.button(
    "AI Chat",
    icon=":material/smart_toy:",
    key="open_copilot_button",
    help="Open MLOps AI Copilot",
    type="primary"
):
        open_copilot()


# --------------------------------------------------

if selected_page == "Overview":
    st.markdown("### Live operations snapshot")
    summary_metrics = payload.get("feature_metrics") or {}
    psi_scores = [v.get("psi", 0) for v in summary_metrics.values() if isinstance(v, dict) and isinstance(v.get("psi"), (int, float))]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Model", model.get("name", "XGBoost"))
    k2.metric("Monitored features", len(summary_metrics))
    k3.metric("Peak PSI", f"{max(psi_scores, default=0):.4f}")
    k4.metric("Recommendation", str(decision.get("decision", "N/A")).upper())
    st.caption(f"Latest archived monitoring run: {run_id}")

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
    st.markdown("### Feature PSI comparison")
    psi_chart = pd.DataFrame([
        {"Feature": name, "PSI": float(value["psi"])}
        for name, value in (payload.get("feature_metrics") or {}).items()
        if isinstance(value, dict) and isinstance(value.get("psi"), (int, float))
    ])
    if not psi_chart.empty:
        st.bar_chart(psi_chart.set_index("Feature"), color="#43d7cb", horizontal=True)
        st.caption("PSI measures distribution shift; it does not establish accuracy degradation.")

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
            type="secondary",
            use_container_width=False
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
with st.expander("System information & methodology", expanded=False):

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
