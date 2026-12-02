from evidently import Report
from evidently.presets import DataDriftPreset
from pathlib import Path
from datetime import datetime, timezone
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[1]

HISTORICAL_PATH = (
    BASE_DIR / "data" / "open_meteo_historical.csv"
)

API_DIR = PROJECT_ROOT / "data" / "api_staging"

OUTPUT_DIR = BASE_DIR / "reports" / "drift"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_MAP = {
    "avg_temp": "avg_temp",
    "min_temp": "min_temp",
    "max_temp": "max_temp",
    "rainfall": "precipitation_sum_mm",
    "air_pressure": "air_pressure_hpa",
    "wind_speed": "wind_speed_kmh"
}

FEATURES = list(FEATURE_MAP)


def calculate_psi(reference, current, bins=10):
    """
    PSI using reference quantile bins.

    Boundary bins include observations outside
    the historical range.
    """
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)

    if (
        len(reference) < 20
        or len(current) < 20
        or not np.isfinite(reference).all()
        or not np.isfinite(current).all()
    ):
        raise ValueError("Invalid PSI input data.")

    edges = np.unique(
        np.quantile(
            reference,
            np.linspace(0, 1, bins + 1)
        )
    )

    if len(edges) < 3:
        raise ValueError(
            "Insufficient unique reference values for PSI."
        )

    edges[0] = -np.inf
    edges[-1] = np.inf

    expected_counts = np.histogram(
        reference, bins=edges
    )[0]

    actual_counts = np.histogram(
        current, bins=edges
    )[0]

    # Add a small pseudocount to avoid log(0).
    expected_pct = (
        expected_counts + 0.5
    ) / (len(reference) + 0.5 * len(expected_counts))

    actual_pct = (
        actual_counts + 0.5
    ) / (len(current) + 0.5 * len(actual_counts))

    return float(np.sum(
        (actual_pct - expected_pct)
        * np.log(actual_pct / expected_pct)
    ))


def severity(psi):
    if psi < 0.10:
        return "No Drift"
    if psi < 0.20:
        return "Low Drift"
    if psi < 0.30:
        return "Moderate Drift"
    return "High Drift"


def load_data():

    historical = pd.read_csv(
        HISTORICAL_PATH,
        parse_dates=["date_of_record"]
    )

    files = list(
        API_DIR.glob("open_meteo_multi_*.csv")
    )

    if not files:
        raise FileNotFoundError(
            "No recent Open-Meteo API batch found."
        )

    # Choose by modification time, not filename.
    latest_file = max(
        files,
        key=lambda path: path.stat().st_mtime
    )

    api = pd.read_csv(
        latest_file,
        parse_dates=["date_of_record"]
    )

    required_historical = (
        {"date_of_record", "station_name"}
        | set(FEATURES)
    )

    required_api = (
        {"date_of_record", "station_name"}
        | set(FEATURE_MAP.values())
    )

    if not required_historical.issubset(historical.columns):
        raise ValueError(
            "Historical dataset is missing required columns."
        )

    if not required_api.issubset(api.columns):
        raise ValueError(
            "API batch is missing required columns."
        )

    if historical[
        ["station_name", "date_of_record"]
    ].duplicated().any():
        raise ValueError(
            "Duplicate historical station-date records."
        )

    if api[
        ["station_name", "date_of_record"]
    ].duplicated().any():
        raise ValueError(
            "Duplicate API station-date records."
        )

    api = api.rename(
        columns={
            api_name: historical_name
            for historical_name, api_name
            in FEATURE_MAP.items()
            if historical_name != api_name
        }
    )

    return historical, api, latest_file


def build_reference(historical, api):

    stations = set(api["station_name"].unique())

    if stations != set(historical["station_name"].unique()):
        raise ValueError(
            "Historical and API station sets differ."
        )

    # Match the same calendar days across years.
    calendar_days = set(
        api["date_of_record"].dt.strftime("%m-%d")
    )

    reference = historical[
        historical["station_name"].isin(stations)
        & historical["date_of_record"]
            .dt.strftime("%m-%d").isin(calendar_days)
    ].copy()

    counts = reference.groupby("station_name").size()

    if set(counts.index) != stations:
        raise ValueError(
            "Some stations have no historical reference."
        )

    samples_per_station = int(counts.min())

    if samples_per_station < 20:
        raise ValueError(
            "Insufficient historical records per station."
        )

    # Balance historical samples across locations.
    reference = (
        reference.groupby(
            "station_name",
            group_keys=False
        )
        .sample(
            n=samples_per_station,
            random_state=42
        )
        .reset_index(drop=True)
    )

    return reference, samples_per_station


def run_drift():

    historical, api, api_path = load_data()

    reference, per_station = build_reference(
        historical, api
    )

    results = {}

    print("\n================================")
    print("OPEN-METEO EXPERIMENTAL DRIFT")
    print("================================")

    print("Historical reference:", len(reference))
    print("Recent API records:", len(api))
    print("Records per historical station:", per_station)

    for feature in FEATURES:

        ref = reference[feature].dropna().to_numpy()
        cur = api[feature].dropna().to_numpy()

        if len(ref) < 20 or len(cur) < 20:
            raise ValueError(
                f"Insufficient records for {feature}"
            )

        psi = calculate_psi(ref, cur)
        ks_stat, ks_p = ks_2samp(ref, cur)

        results[feature] = {
            "psi": round(psi, 4),
            "ks_statistic": round(
                float(ks_stat), 4
            ),
            "ks_pvalue": round(
                float(ks_p), 8
            ),
            "severity": severity(psi),
            "ks_significant": bool(ks_p < 0.05),
            "reference_records": len(ref),
            "current_records": len(cur)
        }

        print(
            f"{feature}: "
            f"PSI={psi:.4f}, "
            f"KS p={ks_p:.6g}, "
            f"Status={severity(psi)}"
        )


    
    # ==========================================
    # EVIDENTLY DRIFT ANALYSIS
    # ==========================================

    print("\nRunning Evidently Drift Analysis...")

    reference_features = (
        reference[FEATURES]
        .copy()
        .reset_index(drop=True)
    )

    current_features = (
        api[FEATURES]
        .copy()
        .reset_index(drop=True)
    )

    evidently_report = Report(
        metrics=[DataDriftPreset()]
    )

    snapshot = evidently_report.run(
        reference_data=reference_features,
        current_data=current_features
    )

    evidently_html = (
        OUTPUT_DIR / "experimental_evidently.html"
    )

    evidently_json = (
        OUTPUT_DIR / "experimental_evidently.json"
    )

    snapshot.save_html(str(evidently_html))

    with open(
        evidently_json,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            snapshot.dict(),
            file,
            indent=4,
            default=str
        )

    print("Evidently HTML:", evidently_html)
    print("Evidently JSON:", evidently_json)

    report = {
        "experiment": True,
        "data_source": "Open-Meteo",
        "reference_source": "Historical Archive API",
        "current_source": "Forecast API",
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "api_batch": api_path.name,
        "reference_records": len(reference),
        "api_records": len(api),
        "stations": api["station_name"].nunique(),
        "features": results,
        "limitations": [
            "Archive and Forecast APIs may use different underlying weather products.",
            "PSI and KS are exploratory monitoring indicators.",
            "Detected drift does not establish model accuracy degradation.",
            "Historical observations are matched by calendar day and station."
        ]
    }

    output = OUTPUT_DIR / "experimental_drift.json"

    with open(
        output,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print("\nExperimental drift completed.")
    print("Report:", output)


if __name__ == "__main__":
    run_drift()
