
from pathlib import Path
import sys
import json

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = (
    PROJECT_ROOT / "experiments" / "open_meteo_training"
)

sys.path.insert(0, str(EXPERIMENT_DIR))

from drift_experimental import calculate_psi, severity
from decision_experimental import get_evidently_flags

REPORT_DIR = EXPERIMENT_DIR / "reports"
RUNS_DIR = EXPERIMENT_DIR / "pipeline_runs"


def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def test_psi():
    reference = np.linspace(10, 40, 500)

    identical = calculate_psi(
        reference, reference.copy()
    )

    shifted = calculate_psi(
        reference, reference + 10
    )

    assert np.isfinite(identical)
    assert np.isfinite(shifted)

    assert abs(identical) < 1e-10
    assert shifted > identical

    print("PSI calculation: PASS")


def test_severity():
    assert severity(0.05) == "No Drift"
    assert severity(0.15) == "Low Drift"
    assert severity(0.25) == "Moderate Drift"
    assert severity(0.35) == "High Drift"

    print("PSI severity thresholds: PASS")


def test_invalid_psi():
    reference = np.linspace(10, 40, 100)

    try:
        calculate_psi(reference, np.array([np.nan] * 100))
    except ValueError:
        print("Invalid PSI input: PASS")
        return

    raise AssertionError(
        "Invalid PSI input was not rejected."
    )


def test_evidently_flags():
    data = {
        "metrics": [
            {
                "metric_name": (
                    "ValueDrift(column=avg_temp,"
                    "method=K-S p_value,threshold=0.05)"
                ),
                "value": 0.01
            },
            {
                "metric_name": (
                    "ValueDrift(column=max_temp,"
                    "method=K-S p_value,threshold=0.05)"
                ),
                "value": 0.40
            }
        ]
    }

    flags = get_evidently_flags(data)

    assert flags["avg_temp"] is True
    assert flags["max_temp"] is False

    print("Evidently feature flags: PASS")


def test_reports():
    drift = load_json(
        REPORT_DIR / "drift" / "experimental_drift.json"
    )

    decision = load_json(
        REPORT_DIR / "drift" / "experimental_decision.json"
    )

    health = load_json(
        REPORT_DIR / "experimental_model_health.json"
    )

    assert len(drift["features"]) == 6

    assert set(drift["features"]) == set(
        health["monitoring"]["features_monitored"]
    )

    assert (
        decision["decision"]["decision"]
        == health["decision"]["decision"]
    )

    assert len(decision["feature_evidence"]) == 6

    print("Report consistency: PASS")


def test_backend_payload():
    runs = sorted(
        path for path in RUNS_DIR.iterdir()
        if path.is_dir()
        and (path / "backend_payload.json").is_file()
    )

    assert runs, "No archived runs found."

    latest = runs[-1]
    payload = load_json(
        latest / "backend_payload.json"
    )

    required = {
        "schema_version",
        "run_id",
        "generated_at",
        "data_source",
        "model",
        "batch",
        "monitoring",
        "decision",
        "diagnosis",
        "feature_evidence",
        "feature_metrics",
        "report_paths",
        "limitations"
    }

    assert required.issubset(payload.keys())

    assert payload["run_id"] == latest.name

    assert len(payload["feature_metrics"]) == 6

    assert (
        payload["decision"]["decision"]
        == payload["monitoring"].get(
            "decision",
            payload["decision"]["decision"]
        )
    )

    print("Backend payload: PASS")


if __name__ == "__main__":

    print("\n================================")
    print("OPEN-METEO EXPERIMENT TEST SUITE")
    print("================================")

    test_psi()
    test_severity()
    test_invalid_psi()
    test_evidently_flags()
    test_reports()
    test_backend_payload()

    print("\nAll experimental tests passed!")
