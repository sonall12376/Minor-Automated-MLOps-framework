
from pathlib import Path
from datetime import datetime, timezone
import sys
import json
import math
import uuid

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src" / "monitoring")
)

from drift_metrics import (
    calculate_psi,
    calculate_ks_test,
    get_drift_severity
)

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "weather_simulator_reference.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "simulations"
)

ALLOWED_FEATURES = [
    "avg_temp",
    "min_temp",
    "max_temp"
]

SCENARIOS = {
    "baseline": 0.0,
    "small_shift": 1.0,
    "medium_shift": 3.0,
    "large_shift": 5.0
}


def load_reference(feature, sample_size=500):

    if feature not in ALLOWED_FEATURES:
        raise ValueError(
            f"Unsupported feature: {feature}"
        )

    df = pd.read_csv(
        DATA_PATH,
        usecols=[feature]
    )

    values = df[feature].dropna()

    if len(values) < sample_size:
        raise ValueError(
            "Insufficient historical records."
        )

    reference = values.sample(
        n=sample_size,
        random_state=42
    ).to_numpy(dtype=float)

    if not np.isfinite(reference).all():
        raise ValueError(
            "Reference contains invalid values."
        )

    return reference


def simulate_drift(
    feature="avg_temp",
    shift=0.0,
    sample_size=500,
    save=True
):

    if feature not in ALLOWED_FEATURES:
        raise ValueError(
            f"Feature must be one of {ALLOWED_FEATURES}"
        )

    if isinstance(shift, bool):
        raise ValueError("Shift must be numeric.")

    try:
        shift = float(shift)
    except (TypeError, ValueError):
        raise ValueError("Shift must be numeric.")

    if not math.isfinite(shift):
        raise ValueError("Shift must be finite.")

    if not -10 <= shift <= 10:
        raise ValueError(
            "Shift must be between -10 and +10 Celsius."
        )

    if (
        isinstance(sample_size, bool)
        or not isinstance(sample_size, int)
        or sample_size < 100
        or sample_size > 5000
    ):
        raise ValueError(
            "Sample size must be an integer from 100 to 5000."
        )

    reference = load_reference(
        feature,
        sample_size
    )

    simulated = reference.copy() + shift

    psi = float(
        calculate_psi(reference, simulated)
    )

    ks_stat, ks_pvalue = calculate_ks_test(
        reference,
        simulated
    )

    if not all(
        math.isfinite(value)
        for value in [psi, ks_stat, ks_pvalue]
    ):
        raise ValueError(
            "Invalid drift metric generated."
        )

    result = {
        "simulation_id": uuid.uuid4().hex,
        "simulation": True,
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "feature": feature,
        "shift_celsius": shift,
        "reference_records": len(reference),
        "simulated_records": len(simulated),
        "psi": round(psi, 4),
        "ks_statistic": round(float(ks_stat), 4),
        "ks_pvalue": round(float(ks_pvalue), 6),
        "severity": get_drift_severity(psi),
        "note": (
            "Controlled synthetic temperature shift. "
            "Not real production drift or proven "
            "model performance degradation."
        )
    }

    if save:

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        output_path = (
            OUTPUT_DIR
            / f"simulation_{result['simulation_id']}.json"
        )

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(result, file, indent=4)

        result["report_path"] = str(output_path)

    return result


def run_simulations():

    results = []

    for name, shift in SCENARIOS.items():

        result = simulate_drift(
            feature="avg_temp",
            shift=shift,
            save=False
        )

        result["scenario"] = name
        results.append(result)

        print(
            f"{name}: "
            f"PSI={result['psi']}, "
            f"KS p={result['ks_pvalue']}, "
            f"Status={result['severity']}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR / "simulation_results.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            {
                "simulation": True,
                "scenarios": results
            },
            file,
            indent=4
        )

    print("\nSimulation Completed")
    print("Report:", output_path)


if __name__ == "__main__":
    run_simulations()
