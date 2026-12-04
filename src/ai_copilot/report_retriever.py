
from pathlib import Path
import json
import re

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_ROOT / "artifacts" / "pipeline_runs"


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_latest_run():
    if not RUNS_DIR.exists():
        raise FileNotFoundError("Pipeline run directory not found.")

    runs = sorted(
        path for path in RUNS_DIR.iterdir()
        if path.is_dir()
        and (path / "run_metadata.json").exists()
        and (path / "backend_payload.json").exists()
    )

    if not runs:
        raise FileNotFoundError("No completed monitoring run found.")

    return runs[-1]


def build_documents(run_dir):
    """Load an archived run and convert its results into searchable documents."""

    run_dir = Path(run_dir)
    payload_path = run_dir / "backend_payload.json"

    if not payload_path.exists():
        raise FileNotFoundError(
            f"Monitoring payload not found: {payload_path}"
        )

    payload = load_json(payload_path)
    documents = []

    def add_document(source, title, content):
        documents.append({
            "source": source,
            "title": title,
            "content": str(content)
        })

    decision = payload.get("decision") or {}
    if not isinstance(decision, dict):
        decision = {}

    decision_name = decision.get("decision", "Not available")
    confidence = decision.get("confidence", "Not available")
    action = decision.get(
        "recommended_action",
        decision.get("action", "Not available")
    )

    add_document(
        "backend_payload.json",
        "Model Decision",
        (
            f"Decision: {decision_name}. "
            f"Confidence: {confidence}. "
            f"Recommended action: {action}."
        )
    )

    feature_metrics = payload.get("feature_metrics") or {}

    if isinstance(feature_metrics, dict):
        for feature, metrics in feature_metrics.items():
            if not isinstance(metrics, dict):
                continue

            add_document(
                "backend_payload.json",
                f"Drift analysis for {feature}",
                (
                    f"Feature: {feature}. "
                    f"PSI: {metrics.get('psi', 'Not available')}. "
                    f"KS p-value: {metrics.get('ks_pvalue', 'Not available')}. "
                    f"Severity: {metrics.get('severity', 'Not available')}."
                )
            )

    diagnosis = payload.get("diagnosis") or {}
    if not isinstance(diagnosis, dict):
        diagnosis = {}

    high_priority = diagnosis.get("high_priority_features", [])
    conflicting = diagnosis.get("conflicting_features", [])
    confirmed = diagnosis.get("confirmed_features", [])

    add_document(
        "backend_payload.json",
        "Feature Diagnosis",
        (
            f"High priority features: {', '.join(map(str, high_priority))}. "
            f"Confirmed features: {', '.join(map(str, confirmed))}. "
            f"Conflicting features: {', '.join(map(str, conflicting))}."
        )
    )

    return documents


def retrieve(query, documents, top_k=3):
    query_terms = set(re.findall(r"\w+", query.lower()))
    scored = []

    for document in documents:
        text = (
            document["title"] + " " + document["content"]
        ).lower()

        terms = set(re.findall(r"\w+", text))
        score = len(query_terms & terms)

        if score > 0:
            scored.append((score, document))

    scored.sort(key=lambda item: item[0], reverse=True)

    return [
        document for _, document in scored[:top_k]
    ]


if __name__ == "__main__":
    run_dir = get_latest_run()
    documents = build_documents(run_dir)

    question = "Why was retraining recommended?"
    results = retrieve(question, documents)

    print("\nQuestion:", question)
    print("Run:", run_dir.name)

    for result in results:
        print("\nSource:", result["source"])
        print("Title:", result["title"])
        print("Content:", result["content"])
