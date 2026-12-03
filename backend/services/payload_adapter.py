
import json
import math
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OLD_RUNS_DIR = PROJECT_ROOT / "artifacts" / "pipeline_runs"

NEW_RUNS_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "open_meteo_training"
    / "pipeline_runs"
)


def load_json(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing file: {path}")

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def find_run(run_id):
    """
    Find a run in the old or new archive.
    """

    if (
        not run_id
        or Path(run_id).name != run_id
        or run_id in (".", "..")
    ):
        raise ValueError("Invalid run ID.")

    for source, directory in [
        ("open_meteo", NEW_RUNS_DIR),
        ("legacy", OLD_RUNS_DIR)
    ]:
        run_dir = directory / run_id

        if (
            run_dir.is_dir()
            and (run_dir / "backend_payload.json").is_file()
        ):
            return source, run_dir

    raise FileNotFoundError(
        f"Archived pipeline run not found: {run_id}"
    )


def valid_float(value, name):
    number = float(value)

    if not math.isfinite(number):
        raise ValueError(f"Invalid {name}: non-finite value")

    return number


def normalize_run(run_id):
    """
    Convert legacy and experimental payloads
    into a common backend-compatible structure.
    """

    source, run_dir = find_run(run_id)

    payload = load_json(run_dir / "backend_payload.json")
    metadata = load_json(run_dir / "run_metadata.json")

    if (
        payload.get("run_id") != run_id
        or metadata.get("run_id") != run_id
    ):
        raise ValueError("Run ID mismatch.")

    if metadata.get("status") != "COMPLETED":
        raise ValueError("Run is not completed.")

    decision = payload["decision"]["decision"]
    metrics = payload["feature_metrics"]

    if not metrics:
        raise ValueError("No feature metrics available.")

    feature_rows = []

    if source == "open_meteo":
        evidence = {
            item["feature"]: item
            for item in payload["feature_evidence"]
        }

        if set(evidence) != set(metrics):
            raise ValueError(
                "Feature evidence does not match metrics."
            )

        for feature, values in metrics.items():
            item = evidence[feature]

            feature_rows.append({
                "feature_name": feature,
                "data_type": "continuous",
                "psi_score": valid_float(
                    values["psi"], "PSI"
                ),
                "ks_p_value": valid_float(
                    values["ks_pvalue"], "KS p-value"
                ),
                "drift_status": (
                    "CONFIRMED_DRIFT"
                    if item["confirmed_drift"]
                    else "MANUAL_REVIEW"
                    if item["conflicting_evidence"]
                    else "NO_DRIFT"
                ),
                "baseline_mean": None,
                "batch_mean": None
            })

        record_count = int(
            payload["batch"]["production_records"]
        )

        predictions = payload.get("predictions", {})

    else:
        details = payload["diagnosis"]["feature_details"]

        for item in details:
            feature_rows.append({
                "feature_name": item["feature"],
                "data_type": "continuous",
                "psi_score": valid_float(
                    item["psi"], "PSI"
                ),
                "ks_p_value": valid_float(
                    item["ks_pvalue"], "KS p-value"
                ),
                "drift_status": (
                    item["drift_status"]
                    .upper()
                    .replace(" ", "_")
                    if item.get("confirmed_drift")
                    else "MANUAL_REVIEW"
                ),
                "baseline_mean": None,
                "batch_mean": None
            })

        record_count = int(
            payload["monitoring"]["production_records"]
        )

        predictions = {}

    psi_values = [
        row["psi_score"]
        for row in feature_rows
    ]

    overall_psi = max(psi_values)

    if source == "open_meteo":
        run_timestamp = metadata.get(
            "generated_at",
            payload["generated_at"]
        )
        execution_time = metadata.get(
            "execution_time_sec", 0.0
        )
    else:
        run_timestamp = metadata["finished_at"]
        execution_time = metadata["execution_time_sec"]

    return {
        "run_id": run_id,
        "source": source,
        "model_name": payload["model"]["name"],
        "record_count": record_count,
        "execution_time_sec": valid_float(
            execution_time, "execution time"
        ),
        "is_drift_detected": (
            decision in ("Retrain", "Investigate", "Monitor")
        ),
        "overall_psi_score": overall_psi,
        "decision": decision.upper(),
        "run_timestamp": datetime.fromisoformat(
            run_timestamp.replace("Z", "+00:00")
        ),
        "status": "COMPLETED",
        "feature_rows": feature_rows,
        "predictions": predictions,
        "payload_path": str(
            run_dir / "backend_payload.json"
        )
    }


if __name__ == "__main__":

    for directory in [OLD_RUNS_DIR, NEW_RUNS_DIR]:
        if not directory.exists():
            continue

        runs = sorted(
            path.name
            for path in directory.iterdir()
            if path.is_dir()
            and (path / "backend_payload.json").is_file()
        )

        if not runs:
            continue

        run_id = runs[-1]

        print("\nChecking run:", run_id)

        result = normalize_run(run_id)

        print("Source:", result["source"])
        print("Model:", result["model_name"])
        print("Decision:", result["decision"])
        print("Records:", result["record_count"])
        print("Features:", len(result["feature_rows"]))
        print("Predictions:", len(
            result["predictions"].get("records", [])
        ))

    print("\nPayload adapter validation completed.")
