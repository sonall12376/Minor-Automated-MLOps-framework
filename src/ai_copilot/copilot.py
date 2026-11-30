
from pathlib import Path
import json
import re

from report_retriever import (
    get_latest_run,
    build_documents,
    retrieve
)


def load_payload(run_dir):
    path = run_dir / "backend_payload.json"

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def answer_question(question):

    run_dir = get_latest_run()
    payload = load_payload(run_dir)

    question_lower = question.lower()

    decision = payload["decision"]
    diagnosis = payload["diagnosis"]
    feature_metrics = payload["feature_metrics"]

    sources = []

    if any(word in question_lower for word in [
        "retrain", "decision", "recommend", "why"
    ]):

        answer = (
            f"The system's current decision is "
            f"{decision['decision']}. "
            f"The recommended action is "
            f"{decision['action']}. "
        )

        confirmed = decision.get(
            "confirmed_drift_features", []
        )

        if confirmed:
            names = [
                item["feature"]
                for item in confirmed
            ]

            answer += (
                "The features identified by the "
                "configured drift checks are: "
                + ", ".join(names) + "."
            )

        answer += (
            " This is a drift-based recommendation, "
            "not proof that model accuracy has decreased."
        )

        sources = [
            "backend_payload.json",
            "api_decision.json"
        ]

    elif any(word in question_lower for word in [
        "feature", "temperature", "drift", "psi", "ks"
    ]):

        details = []

        for feature, metrics in feature_metrics.items():

            details.append(
                f"{feature}: PSI={metrics['psi']}, "
                f"KS p-value={metrics['ks_pvalue']}, "
                f"status={metrics['severity']}"
            )

        answer = (
            "The monitored feature results are: "
            + "; ".join(details) + ". "
            + "High-priority features: "
            + ", ".join(
                diagnosis.get("high_priority_features", [])
            )
            + ". Conflicting features: "
            + ", ".join(
                diagnosis.get("conflicting_features", [])
            )
            + "."
        )

        sources = [
            "api_drift_test.json",
            "api_model_health_report.json"
        ]

    else:

        documents = build_documents(run_dir)
        matches = retrieve(
            question,
            documents,
            top_k=3
        )

        if matches:
            answer = " ".join(
                item["content"]
                for item in matches
            )

            sources = list({
                item["source"]
                for item in matches
            })

        else:
            answer = (
                "I could not find enough information "
                "in the monitoring reports to answer "
                "that question reliably."
            )

    return {
        "question": question,
        "answer": answer,
        "run_id": run_dir.name,
        "sources": sources
    }


if __name__ == "__main__":

    questions = [
        "Why was retraining recommended?",
        "Which features have drift?",
        "What is the PSI of average temperature?"
    ]

    for question in questions:

        result = answer_question(question)

        print("\nQuestion:", result["question"])
        print("Answer:", result["answer"])
        print("Sources:", result["sources"])
