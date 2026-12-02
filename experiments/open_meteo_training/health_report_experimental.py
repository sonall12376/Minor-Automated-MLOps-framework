
from pathlib import Path
from datetime import datetime, timezone
import json

BASE_DIR = Path(__file__).resolve().parent

TRAINING_PATH = (
    BASE_DIR / "reports" / "selected_model_evaluation.json"
)
COMPARISON_PATH = BASE_DIR / "reports" / "model_comparison.json"
DRIFT_PATH = BASE_DIR / "reports" / "drift" / "experimental_drift.json"
DECISION_PATH = BASE_DIR / "reports" / "drift" / "experimental_decision.json"
SHAP_PATH = BASE_DIR / "reports" / "shap" / "diagnosis_report.json"

OUTPUT_PATH = BASE_DIR / "reports" / "experimental_model_health.json"


def load_json(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing report: {path}")

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def generate_health_report():

    training = load_json(TRAINING_PATH)
    comparison = load_json(COMPARISON_PATH)
    drift = load_json(DRIFT_PATH)
    decision = load_json(DECISION_PATH)
    shap = load_json(SHAP_PATH)

    selected_model = comparison["selected_model"]

    if selected_model != training["model"]:
        raise ValueError(
            "Selected model and training report disagree."
        )

    feature_evidence = decision["feature_evidence"]

    high_priority = [
        item["feature"]
        for item in feature_evidence
        if item["priority"] == "High"
    ]

    investigate = [
        item["feature"]
        for item in feature_evidence
        if item["priority"] == "Investigate"
    ]

    manual_review = [
        item["feature"]
        for item in feature_evidence
        if item["priority"] == "Manual Review"
    ]

    report = {
        "schema_version": "1.0",
        "experiment": True,
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "model": {
            "name": selected_model,
            "data_source": "Open-Meteo Historical Archive",
            "training_period": training["training_period"],
            "validation_period": training["validation_period"],
            "test_period": training["test_period"],
            "validation_metrics": training["validation_metrics"],
            "test_metrics": training["test_metrics"]
        },

        "monitoring": {
            "reference_source": drift["reference_source"],
            "current_source": drift["current_source"],
            "reference_records": drift["reference_records"],
            "current_records": drift["api_records"],
            "stations": drift["stations"],
            "features_monitored": list(
                drift["features"].keys()
            ),
            "feature_metrics": drift["features"]
        },

        "decision": decision["decision"],

        "diagnosis": {
            "high_priority_features": high_priority,
            "investigate_features": investigate,
            "manual_review_features": manual_review,
            "confirmed_drift_features": decision[
                "confirmed_drift_features"
            ],
            "shap_source": shap["source"],
            "shap_sample_records": shap["sample_records"],
            "top_shap_features": shap["top_features"]
        },

        "limitations": list(dict.fromkeys(
            drift.get("limitations", [])
            + decision.get("limitations", [])
        ))
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print("\n================================")
    print("EXPERIMENTAL MODEL HEALTH REPORT")
    print("================================")

    print("Model:", selected_model)
    print("Test F1:", training["test_metrics"]["f1_score"])
    print("Monitored Features:",
          len(drift["features"]))
    print("Final Decision:",
          decision["decision"]["decision"])
    print("High Priority Features:", high_priority)
    print("Investigate Features:", investigate)
    print("Manual Review Features:", manual_review)
    print("\nReport:", OUTPUT_PATH)


if __name__ == "__main__":
    generate_health_report()
