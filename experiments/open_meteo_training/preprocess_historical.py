
from pathlib import Path
import json

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

INPUT_PATH = (
    BASE_DIR / "data" / "open_meteo_historical.csv"
)

OUTPUT_PATH = (
    BASE_DIR / "data" / "open_meteo_processed.csv"
)

REPORT_PATH = (
    BASE_DIR / "data" / "preprocessing_report.json"
)

FEATURES = [
    "avg_temp",
    "min_temp",
    "max_temp",
    "rainfall",
    "wind_speed",
    "air_pressure",
    "latitude",
    "longitude",
    "elevation"
]


def preprocess():

    df = pd.read_csv(
        INPUT_PATH,
        parse_dates=["date_of_record"]
    )

    print("\nHISTORICAL DATA VALIDATION")
    print("Original records:", len(df))
    print("Stations:", df["station_name"].nunique())

    required = [
        "date_of_record",
        "station_name"
    ] + FEATURES

    missing_columns = set(required) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if df[required].isna().any().any():
        raise ValueError(
            "Historical dataset contains missing values."
        )

    if df[
        ["station_name", "date_of_record"]
    ].duplicated().any():
        raise ValueError(
            "Duplicate station-date records detected."
        )

    if not (
        (df["min_temp"] <= df["avg_temp"])
        & (df["avg_temp"] <= df["max_temp"])
    ).all():
        raise ValueError(
            "Invalid temperature ordering."
        )

    if (df["rainfall"] < 0).any():
        raise ValueError(
            "Negative precipitation detected."
        )

    # Sort records chronologically per station.
    df = df.sort_values(
        ["station_name", "date_of_record"]
    ).reset_index(drop=True)

    # Create next-calendar-day target.
    grouped = df.groupby("station_name")

    next_date = grouped["date_of_record"].shift(-1)
    next_rainfall = grouped["rainfall"].shift(-1)

    consecutive_day = (
        next_date - df["date_of_record"]
    ).dt.days.eq(1)

    valid_target = (
        consecutive_day
        & next_rainfall.notna()
    )

    # Remove last days and non-consecutive records
    # where the next-day label cannot be established.
    df = df.loc[valid_target].copy()

    df["RainTomorrow"] = (
        next_rainfall.loc[valid_target] >= 1.0
    ).astype(int)

    # Add time features.
    df["month_num"] = (
        df["date_of_record"].dt.month
    )

    df["day_of_year"] = (
        df["date_of_record"].dt.dayofyear
    )

    # Define chronological splits.
    years = df["date_of_record"].dt.year

    df["split"] = np.select(
        [
            years <= 2023,
            years == 2024,
            years == 2025
        ],
        [
            "train",
            "validation",
            "test"
        ],
        default="excluded"
    )

    if (df["split"] == "excluded").any():
        raise ValueError(
            "Unexpected dates outside split periods."
        )

    # Save processed data.
    df.to_csv(OUTPUT_PATH, index=False)

    report = {
        "source": "Open-Meteo Historical Archive API",
        "original_records": 40180,
        "processed_records": len(df),
        "stations": df["station_name"].nunique(),
        "target": "RainTomorrow",
        "target_definition": (
            "1 if next calendar day's total "
            "precipitation is >= 1.0 mm; else 0"
        ),
        "train_records": int(
            (df["split"] == "train").sum()
        ),
        "validation_records": int(
            (df["split"] == "validation").sum()
        ),
        "test_records": int(
            (df["split"] == "test").sum()
        ),
        "positive_target_rate": round(
            float(df["RainTomorrow"].mean()),
            4
        )
    }

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print("\nPREPROCESSING COMPLETED")
    print("Processed records:", len(df))
    print("Train:", report["train_records"])
    print("Validation:", report["validation_records"])
    print("Test:", report["test_records"])
    print("RainTomorrow positive rate:",
          report["positive_target_rate"])
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    preprocess()
