
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
import json

BASE_DIR = Path(__file__).resolve().parent

REPORT_DIR = BASE_DIR / "reports"
DRIFT_DIR = REPORT_DIR / "drift"

RUNS_DIR = BASE_DIR / "pipeline_runs"

HEALTH_PATH = REPORT_DIR / "experimental_model_health.json"
DRIFT_PATH = DRIFT_DIR / "experimental_drift.json"
DECISION_PATH = DRIFT_DIR / "experimental_decision.json"
EVIDENTLY_PATH = DRIFT_DIR / "experimental_evidently.html"

MODEL_PATH = BASE_DIR / "models" / "selected_model.joblib"
PREDICTIONS_PATH = (
    REPORT_DIR / "predictions" / "api_predictions.json"
)


def load_json(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Required report missing: {path}"
        )

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def generate_experimental_payload():

    health = load_json(HEALTH_PATH)
    drift = load_json(DRIFT_PATH)
    decision = load_json(DECISION_PATH)
    predictions = load_json(PREDICTIONS_PATH)

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Selected model missing: {MODEL_PATH}"
        )

    if not EVIDENTLY_PATH.is_file():
        raise FileNotFoundError(
            f"Evidently report missing: {EVIDENTLY_PATH}"
        )

    # Verify the reports describe the same decision.
    final_decision = decision["decision"]["decision"]

    if health["decision"]["decision"] != final_decision:
        raise ValueError(
            "Health and decision reports disagree."
        )

    if set(drift["features"]) != set(
        health["monitoring"]["features_monitored"]
    ):
        raise ValueError(
            "Monitored feature lists do not match."
        )
    # Verify predictions belong to the same API batch.
    if predictions["api_batch"] != drift["api_batch"]:
        raise ValueError(
            "Prediction and drift reports use different API batches."
        )

    if predictions["total_predictions"] != drift["api_records"]:
        raise ValueError(
            "Prediction count does not match API record count."
        )

    # Unique experimental run ID.
    run_id = (
        datetime.now(timezone.utc).strftime(
            "%Y%m%d_%H%M%S"
        )
        + "_"
        + uuid4().hex[:8]
    )

    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    # Keep the same top-level structure as the
    # existing backend payload.
    payload = {
        "schema_version": "1.0",
        "run_id": run_id,
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "data_source": "Open-Meteo",
        "model": health["model"],
        "batch": {
            "reference_records": drift["reference_records"],
            "production_records": drift["api_records"],
            "stations": drift["stations"]
        },
        "monitoring": health["monitoring"],
        "decision": decision["decision"],
        "diagnosis": health["diagnosis"],
        "feature_evidence": decision["feature_evidence"],
        "feature_metrics": drift["features"],
         "predictions": {
            "total_predictions": predictions["total_predictions"],
            "predicted_rainy_cases": predictions["predicted_rainy_cases"],
            "records": predictions["predictions"]
        },
        "report_paths": {
            "health_report": str(
                run_dir / "experimental_model_health.json"
            ),
            "evidently_html": str(
                run_dir / "experimental_evidently.html"
            )
        },
        "limitations": health.get("limitations", [])
    }

    
    # Archive all evidence for this run.
    files_to_archive = [
        HEALTH_PATH,
        DRIFT_PATH,
        DECISION_PATH,
        EVIDENTLY_PATH,
        PREDICTIONS_PATH,
        DRIFT_DIR / "experimental_evidently.json",
        REPORT_DIR / "selected_model_evaluation.json",
        REPORT_DIR / "model_comparison.json",
        REPORT_DIR / "shap" / "diagnosis_report.json"
    ]

    for source in files_to_archive:
        if not source.is_file():
            raise FileNotFoundError(
                f"Missing archive file: {source}"
            )

        destination = run_dir / source.name
        destination.write_bytes(source.read_bytes())


    output_path = run_dir / "backend_payload.json"

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(payload, file, indent=4)

    metadata = {
        "run_id": run_id,
        "status": "COMPLETED",
        "experiment": True,
        "generated_at": payload["generated_at"],
        "decision": final_decision,
        "model": health["model"]["name"],
        "reports": sorted(
            path.name
            for path in run_dir.iterdir()
            if path.is_file()
        )
    }

    with open(
        run_dir / "run_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\n================================")
    print("EXPERIMENTAL BACKEND PAYLOAD")
    print("================================")

    print("Run ID:", run_id)
    print("Model:", health["model"]["name"])
    print("Decision:", final_decision)
    print("Monitored Features:",
          len(payload["feature_metrics"]))
    print("Payload:", output_path)

    return output_path


if __name__ == "__main__":
    generate_experimental_payload()
