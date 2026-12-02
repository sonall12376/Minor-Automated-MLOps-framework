
from pathlib import Path
from datetime import datetime, timezone
import subprocess
import sys
import json
import os

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[1]
PYTHON = sys.executable

REPORTS = BASE_DIR / "reports"
DRIFT_DIR = REPORTS / "drift"
API_DIR = PROJECT_ROOT / "data" / "api_staging"

MODEL_PATH = BASE_DIR / "models" / "selected_model.joblib"


STEPS = [
    (
        "Fresh Open-Meteo Ingestion",
        PROJECT_ROOT / "src" / "data_ingestion"
        / "open_meteo_ingestion.py"
    ),
    (
        "API Rain Predictions",
        BASE_DIR / "predict_api.py"
    ),
    (
        "Experimental PSI, KS and Evidently",
        BASE_DIR / "drift_experimental.py"
    ),
    (
        "Experimental Decision Engine",
        BASE_DIR / "decision_experimental.py"
    ),
    (
        "Experimental Model Health Report",
        BASE_DIR / "health_report_experimental.py"
    ),
    (
        "Experimental Backend Payload",
        BASE_DIR / "backend_payload_experimental.py"
    )
]


REQUIRED_REPORTS = [
    DRIFT_DIR / "experimental_drift.json",
    DRIFT_DIR / "experimental_evidently.json",
    DRIFT_DIR / "experimental_evidently.html",
    DRIFT_DIR / "experimental_decision.json",
    REPORTS / "experimental_model_health.json",
    REPORTS / "predictions" / "api_predictions.json"
]


def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def latest_api_file():
    files = list(API_DIR.glob("open_meteo_multi_*.csv"))

    if not files:
        raise FileNotFoundError("No API batches found.")

    return max(files, key=lambda p: p.stat().st_mtime)


def run_script(name, script):
    if not script.is_file():
        raise FileNotFoundError(
            f"Missing script: {script}"
        )

    print(f"\nRunning: {name}", flush=True)

    subprocess.run(
        [PYTHON, str(script)],
        cwd=PROJECT_ROOT,
        check=True
    )

    print(f"Completed: {name}", flush=True)


def main():
    started = datetime.now(timezone.utc)

    print("\n================================")
    print("AUTOMATED OPEN-METEO MLOPS PIPELINE")
    print("================================")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Selected model missing: {MODEL_PATH}"
        )

    # Clear experimental working reports only.
    # Previously archived runs remain untouched.
    for path in REQUIRED_REPORTS:
        if path.exists():
            path.unlink()

    # Track the previous API batch.
    previous_api = (
        latest_api_file()
        if list(API_DIR.glob("open_meteo_multi_*.csv"))
        else None
    )

    # Step 1: Fetch a new API batch.
    run_script(*STEPS[0])

    current_api = latest_api_file()

    if current_api == previous_api:
        raise RuntimeError(
            "No new API batch was generated."
        )

    if current_api.stat().st_mtime < started.timestamp() - 2:
        raise RuntimeError(
            "API batch appears outdated."
        )

    # Step 2-4: Generate monitoring reports.
    for name, script in STEPS[1:5]:
        run_script(name, script)

    # Verify reports before archiving.
    for path in REQUIRED_REPORTS:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required report missing: {path}"
            )

        if path.stat().st_mtime < started.timestamp() - 2:
            raise RuntimeError(
                f"Report appears outdated: {path}"
            )

    drift = load_json(
        DRIFT_DIR / "experimental_drift.json"
    )
    predictions = load_json(
    REPORTS / "predictions" / "api_predictions.json"
)
    if predictions["api_batch"] != current_api.name:
        raise ValueError(
            "Predictions and drift use different API batches."
    )

    decision = load_json(
        DRIFT_DIR / "experimental_decision.json"
    )

    health = load_json(
        REPORTS / "experimental_model_health.json"
    )

    if drift["api_batch"] != current_api.name:
        raise ValueError(
            "Drift report references a different API batch."
        )

    if (
        decision["decision"]["decision"]
        != health["decision"]["decision"]
    ):
        raise ValueError(
            "Decision and health reports disagree."
        )

    if set(drift["features"]) != set(
        health["monitoring"]["features_monitored"]
    ):
        raise ValueError(
            "Monitored feature lists disagree."
        )

    # Step 5: Archive and generate payload.
    run_script(*STEPS[5])

    runs_dir = BASE_DIR / "pipeline_runs"

    run_dirs = sorted(
        path for path in runs_dir.iterdir()
        if path.is_dir()
        and (path / "backend_payload.json").is_file()
    )

    if not run_dirs:
        raise FileNotFoundError(
            "No archived payload generated."
        )

    latest_run = run_dirs[-1]

    if latest_run.stat().st_mtime < started.timestamp() - 2:
        raise RuntimeError(
            "Archived run appears outdated."
        )

    payload = load_json(
        latest_run / "backend_payload.json"
    )

    if payload["run_id"] != latest_run.name:
        raise ValueError(
            "Archived payload Run ID mismatch."
        )

    if (
        payload["decision"]["decision"]
        != decision["decision"]["decision"]
    ):
        raise ValueError(
            "Archived payload decision mismatch."
        )

    finished = datetime.now(timezone.utc)

    print("\n================================")
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("================================")

    print("Run ID:", payload["run_id"])
    print("Execution Time:",
          round(
              (finished - started).total_seconds(), 2
          ),
          "seconds")
    print("Model:", health["model"]["name"])
    print("Decision:", payload["decision"]["decision"])
    print("Monitored Features:",
          len(payload["feature_metrics"]))
    print("Archived At:", latest_run)


if __name__ == "__main__":
    main()
