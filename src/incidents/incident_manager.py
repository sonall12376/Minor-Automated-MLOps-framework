
from pathlib import Path
from datetime import datetime, timezone
import json
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RUNS_DIR = PROJECT_ROOT / "artifacts" / "pipeline_runs"

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "incidents"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def get_latest_run():
    runs = sorted(
        path for path in RUNS_DIR.iterdir()
        if path.is_dir()
        and (path / "backend_payload.json").exists()
        and (path / "run_metadata.json").exists()
    )

    if not runs:
        raise FileNotFoundError(
            "No completed pipeline run found."
        )

    return runs[-1]


def generate_incident(run_id=None):

    if run_id is None:
        run_dir = get_latest_run()
    else:
        run_dir = RUNS_DIR / run_id

    payload = load_json(
        run_dir / "backend_payload.json"
    )

    decision = payload["decision"]
    status = decision["decision"]

    if status == "Healthy":
        print("No incident required.")
        return None

    severity_map = {
        "Monitor": "Low",
        "Investigate": "Medium",
        "Retrain": "High",
        "Manual Review": "Medium"
    }

    severity = severity_map.get(
        status,
        "Medium"
    )

    confirmed = [
        item["feature"]
        for item in decision.get(
            "confirmed_drift_features", []
        )
    ]

    incident = {
        "incident_id": (
            "INC-" + payload["run_id"]
        ),
        "run_id": payload["run_id"],
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "incident_type": "Data Drift",
        "severity": severity,
        "status": "Open",
        "monitoring_decision": status,
        "affected_features": confirmed,
        "conflicting_features": decision.get(
            "conflicting_features", []
        ),
        "recommended_action": decision["action"],
        "data_source": payload["data_source"],
        "note": (
            "Drift incident generated from monitoring "
            "results. This does not confirm model "
            "performance degradation."
        )
    }

    output_path = (
        OUTPUT_DIR
        / f"{incident['incident_id']}.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(incident, file, indent=4)

    print("\nIncident Generated")
    print("Incident ID:", incident["incident_id"])
    print("Severity:", incident["severity"])
    print("Decision:", status)
    print("Affected Features:", confirmed)
    print("Report:", output_path)

    return incident


if __name__ == "__main__":

    run_id = (
        sys.argv[1]
        if len(sys.argv) > 1
        else None
    )

    generate_incident(run_id)
