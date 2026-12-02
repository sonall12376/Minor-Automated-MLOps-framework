
from pathlib import Path
from datetime import datetime, timezone
import json

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[1]

MODEL_PATH = BASE_DIR / "models" / "selected_model.joblib"
API_DIR = PROJECT_ROOT / "data" / "api_staging"
OUTPUT_DIR = BASE_DIR / "reports" / "predictions"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def generate_predictions():

    # Load selected model
    model = joblib.load(MODEL_PATH)

    # Find latest API batch
    files = list(
        API_DIR.glob("open_meteo_multi_*.csv")
    )

    if not files:
        raise FileNotFoundError(
            "No Open-Meteo API data found."
        )

    latest = max(
        files,
        key=lambda p: p.stat().st_mtime
    )

    api = pd.read_csv(latest)

    # Align API column names with training features
    api = api.rename(columns={
        "precipitation_sum_mm": "rainfall",
        "air_pressure_hpa": "air_pressure",
        "wind_speed_kmh": "wind_speed",
        "elevation_m": "elevation"
    })

    api["date_of_record"] = pd.to_datetime(
        api["date_of_record"]
    )

    api["month_num"] = api["date_of_record"].dt.month
    api["day_of_year"] = api["date_of_record"].dt.dayofyear

    # Extract exact features used during training
    features = list(
        model.named_steps["preprocessor"].feature_names_in_
    )

    missing = set(features) - set(api.columns)

    if missing:
        raise ValueError(
            f"Missing model features: {sorted(missing)}"
        )

    X = api[features]

    if X.isna().any().any():
        raise ValueError(
            "API model input contains missing values."
        )

    # Predict next-day rain probability
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    output = pd.DataFrame({
        "station_name": api["station_name"],
        "observation_date": api["date_of_record"].dt.strftime(
            "%Y-%m-%d"
        ),
        "target_date": (
            api["date_of_record"] + pd.Timedelta(days=1)
        ).dt.strftime("%Y-%m-%d"),
        "predicted_rain_tomorrow": predictions.astype(int),
        "rain_probability": np.round(
            probabilities, 4
        )
    })

    output = output.sort_values(
        ["station_name", "observation_date"]
    ).reset_index(drop=True)

    csv_path = OUTPUT_DIR / "api_predictions.csv"
    json_path = OUTPUT_DIR / "api_predictions.json"

    output.to_csv(csv_path, index=False)

    report = {
        "model": "XGBoost",
        "data_source": "Open-Meteo",
        "api_batch": latest.name,
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "total_predictions": len(output),
        "predicted_rainy_cases": int(
            output["predicted_rain_tomorrow"].sum()
        ),
        "prediction_definition": (
            "Probability that next calendar day's "
            "total precipitation is >= 1 mm, "
            "conditional on the observation-day features."
        ),
        "predictions": output.to_dict(
            orient="records"
        )
    }

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print("\n================================")
    print("OPEN-METEO API PREDICTIONS")
    print("================================")

    print("API Batch:", latest.name)
    print("Total Predictions:", len(output))
    print("Predicted Rainy Cases:",
          report["predicted_rainy_cases"])

    print("\nSample Predictions:")
    print(output.head().to_string(index=False))

    print("\nCSV:", csv_path)
    print("JSON:", json_path)


if __name__ == "__main__":
    generate_predictions()
