
from pathlib import Path
import json
import re

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OLD_RUNS_DIR = PROJECT_ROOT / "artifacts" / "pipeline_runs"

NEW_RUNS_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "open_meteo_training"
    / "pipeline_runs"
)

RUNS_DIRS = [NEW_RUNS_DIR, OLD_RUNS_DIR]


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)



def get_run_by_id(run_id):
    """Find a specific archived run in either pipeline."""

    if (
        not isinstance(run_id, str)
        or not run_id
        or Path(run_id).name != run_id
        or run_id in (".", "..")
        or "/" in run_id
        or "\\" in run_id
    ):
        raise ValueError("Invalid monitoring run ID.")

    for directory in RUNS_DIRS:
        run_dir = directory / run_id

        if (
            run_dir.is_dir()
            and (run_dir / "backend_payload.json").is_file()
            and (run_dir / "run_metadata.json").is_file()
        ):
            return run_dir

    raise FileNotFoundError(
        f"Monitoring run not found: {run_id}"
    )


def get_latest_run():
    """Find the newest valid run across both archives."""

    runs = []

    for directory in RUNS_DIRS:
        if not directory.is_dir():
            continue

        for run_dir in directory.iterdir():
            if (
                run_dir.is_dir()
                and (run_dir / "backend_payload.json").is_file()
                and (run_dir / "run_metadata.json").is_file()
            ):
                runs.append(run_dir)

    if not runs:
        raise FileNotFoundError(
            "No archived monitoring runs found."
        )

    return max(
        runs,
        key=lambda path: path.name
    )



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
    
    conflicting = diagnosis.get(
        "conflicting_features",
        diagnosis.get("manual_review_features", [])
    )
    
    confirmed = diagnosis.get(
    "confirmed_drift_features",
    diagnosis.get("confirmed_features", [])
    )
    
    confirmed_names = [
    item.get("feature", "Unknown")
    if isinstance(item, dict)
    else str(item)
    for item in confirmed\
    ]

    add_document(
        "backend_payload.json",
        "Feature Diagnosis",
        (
            f"High priority features: {', '.join(map(str, high_priority))}. "
            f"Confirmed features: {', '.join(confirmed_names)}. "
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
