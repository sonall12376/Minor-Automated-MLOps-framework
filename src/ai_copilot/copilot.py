
from pathlib import Path
import json

from src.ai_copilot.report_retriever import (
    get_latest_run,
    get_run_by_id,
    build_documents,
    retrieve
)


def answer_question(question: str, run_id=None):
    """Answer an MLOps monitoring question using archived reports."""

    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    # Find the latest archived pipeline run
    run_dir = (
    get_run_by_id(run_id)
    if run_id
    else get_latest_run()
)

    payload_path = run_dir / "backend_payload.json"

    if not payload_path.exists():
        raise FileNotFoundError("Monitoring payload was not found.")

    # Load the monitoring payload
    with open(payload_path, "r", encoding="utf-8") as file:
        payload = json.load(file)

    # IMPORTANT: build_documents expects a folder path, not a dictionary
    documents = build_documents(run_dir)

    # Retrieve relevant monitoring evidence
    relevant_documents = retrieve(
        question,
        documents,
        top_k=5
    )

    decision = payload.get("decision") or {}
    if not isinstance(decision, dict):
        decision = {}

    model_decision = decision.get(
        "decision",
        "Not available"
    )

    confidence = decision.get(
        "confidence",
        "Not available"
    )

    recommended_action = decision.get(
        "recommended_action",
        decision.get("action", "Not available")
    )

    feature_metrics = payload.get("feature_metrics") or {}
    feature_summary = []

    if isinstance(feature_metrics, dict):
        for feature, metrics in feature_metrics.items():
            if not isinstance(metrics, dict):
                continue

            feature_summary.append(
                f"{feature}: "
                f"PSI={metrics.get('psi', 'Not available')}, "
                f"KS p-value={metrics.get('ks_pvalue', 'Not available')}, "
                f"Severity={metrics.get('severity', 'Not available')}"
            )

    diagnosis = payload.get("diagnosis") or {}
    if not isinstance(diagnosis, dict):
        diagnosis = {}

    confirmed_features = diagnosis.get(
        "confirmed_drift_features",
        diagnosis.get("confirmed_features", [])
    )
    
    conflicting_features = diagnosis.get(
        "conflicting_features",
        diagnosis.get("manual_review_features", [])
    )
    
    confirmed_features = [
        item.get("feature", "Unknown")
        if isinstance(item, dict)
        else str(item)
        for item in confirmed_features
    ]

    evidence = "\n".join(
        f"[{doc['source']}] {doc['title']}: {doc['content']}"
        for doc in relevant_documents
    )

    if not evidence:
        evidence = "No directly matching evidence was retrieved."

    answer = f"""
Current MLOps Monitoring Results

Run ID: {payload.get('run_id', run_dir.name)}

Model Decision: {model_decision}

Confidence: {confidence}

Recommended Action: {recommended_action}

Feature-Level Drift:
{chr(10).join(feature_summary) if feature_summary else "Feature metrics are unavailable."}

Confirmed Drift Features: {confirmed_features}

Conflicting Features: {conflicting_features}

Relevant Monitoring Evidence:
{evidence}

Important: Data drift indicates a change in feature distribution.
It does not by itself prove that model prediction accuracy has decreased.
""".strip()

    return {
        "question": question,
        "answer": answer,
        "run_id": payload.get("run_id", run_dir.name),
        "sources": [
            doc["source"] for doc in relevant_documents
        ],
        "mode": "Offline Rule-Based"
    }


if __name__ == "__main__":
    result = answer_question(
        "What is the current model decision?"
    )
    print(result["answer"])
