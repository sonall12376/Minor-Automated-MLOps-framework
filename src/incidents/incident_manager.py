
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
    if not RUNS_DIR.exists():
        raise FileNotFoundError("Pipeline runs directory not found.")

    runs = sorted(
        path for path in RUNS_DIR.iterdir()
        if path.is_dir()
        and (path / "backend_payload.json").exists()
        and (path / "run_metadata.json").exists()
    )

    if not runs:
        raise FileNotFoundError("No completed pipeline run found.")

    return runs[-1]


def generate_incident(run_id=None):

    run_dir = (
        get_latest_run()
        if run_id is None
        else RUNS_DIR / run_id
    )

    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run not found: {run_dir.name}")

    payload_path = run_dir / "backend_payload.json"

    if not payload_path.exists():
        raise FileNotFoundError("Monitoring payload not found.")

    payload = load_json(payload_path)

    decision = payload.get("decision") or {}
    diagnosis = payload.get("diagnosis") or {}

    status = decision.get("decision", "Unknown")

    if status == "Healthy":
        print("No incident required. Monitoring status is Healthy.")
        return None

    severity_map = {
        "Monitor": "Low",
        "Investigate": "Medium",
        "Retrain": "High",
        "Manual Review": "Medium"
    }

    severity = severity_map.get(status, "Medium")

    confirmed = decision.get("confirmed_drift_features", [])

    # Support both string and dictionary feature formats.
    confirmed_features = [
        item if isinstance(item, str) else item.get("feature")
        for item in confirmed
        if isinstance(item, (str, dict))
    ]

    conflicting_features = (
        decision.get("conflicting_features")
        or diagnosis.get("conflicting_features", [])
    )

    incident = {
        "incident_id": f"INC-{payload.get('run_id', run_dir.name)}",
        "run_id": payload.get("run_id", run_dir.name),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "incident_type": "Data Drift",
        "severity": severity,
        "status": "Open",
        "monitoring_decision": status,
        "confidence": decision.get("confidence", "Not available"),
        "affected_features": confirmed_features,
        "conflicting_features": conflicting_features,
        "recommended_action": (
            decision.get("action")
            or decision.get("recommended_action")
            or "Manual investigation required"
        ),
        "data_source": payload.get("data_source", "Not available"),
        "note": (
            "Incident generated from monitoring results. "
            "Conflicting features are not treated as confirmed drift. "
            "Data drift alone does not prove model performance degradation."
        )
    }

    output_path = OUTPUT_DIR / f"{incident['incident_id']}.json"

    # Deterministic incident ID prevents duplicate files for the same run.
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(incident, file, indent=4)

    print("\nIncident Generated")
    print("Incident ID:", incident["incident_id"])
    print("Severity:", incident["severity"])
    print("Decision:", status)
    print("Affected Features:", confirmed_features)
    print("Conflicting Features:", conflicting_features)
    print("Report:", output_path)

    return incident


if __name__ == "__main__":
    run_id = sys.argv[1] if len(sys.argv) > 1 else None
    generate_incident(run_id)
