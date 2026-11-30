
from pathlib import Path
import json
import re

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RUNS_DIR = (
    PROJECT_ROOT / "artifacts" / "pipeline_runs"
)


def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def get_latest_run():
    if not RUNS_DIR.exists():
        raise FileNotFoundError(
            "Pipeline run directory not found."
        )

    runs = sorted(
        path for path in RUNS_DIR.iterdir()
        if path.is_dir()
        and (path / "run_metadata.json").exists()
        and (path / "backend_payload.json").exists()
    )

    if not runs:
        raise FileNotFoundError(
            "No completed monitoring run found."
        )

    return runs[-1]


def build_documents(run_dir):
    """
    Convert monitoring results into searchable documents.
    """

    payload = load_json(
        run_dir / "backend_payload.json"
    )

    documents = []

    def add_document(source, title, content):
        documents.append({
            "source": source,
            "title": title,
            "content": content
        })

    decision = payload["decision"]

    add_document(
        "backend_payload.json",
        "Model Decision",
        (
            f"Decision: {decision['decision']}. "
            f"Confidence: {decision['confidence']}. "
            f"Recommended action: {decision['action']}."
        )
    )

    for feature, metrics in payload["feature_metrics"].items():

        add_document(
            "api_drift_test.json",
            f"Drift analysis for {feature}",
            (
                f"Feature: {feature}. "
                f"PSI: {metrics['psi']}. "
                f"KS p-value: {metrics['ks_pvalue']}. "
                f"PSI severity: {metrics['severity']}."
            )
        )

    diagnosis = payload["diagnosis"]

    add_document(
        "api_model_health_report.json",
        "Feature Diagnosis",
        (
            "High priority features: "
            + ", ".join(
                diagnosis.get("high_priority_features", [])
            )
            + ". Conflicting features: "
            + ", ".join(
                diagnosis.get("conflicting_features", [])
            )
            + "."
        )
    )

    return documents


def retrieve(query, documents, top_k=3):

    query_terms = set(
        re.findall(r"\w+", query.lower())
    )

    scored = []

    for document in documents:

        text = (
            document["title"] + " " + document["content"]
        ).lower()

        terms = set(re.findall(r"\w+", text))

        score = len(query_terms & terms)

        if score > 0:
            scored.append((score, document))

    scored.sort(
        key=lambda item: item[0],
        reverse=True
    )

    return [
        document
        for _, document in scored[:top_k]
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
