
from pathlib import Path
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import time

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = PROJECT_ROOT / "experiments" / "open_meteo_training"
DATA_DIR = BASE_DIR / "data"
STATION_DIR = DATA_DIR / "stations"

STATION_DIR.mkdir(parents=True, exist_ok=True)

API_URL = "https://archive-api.open-meteo.com/v1/archive"
START_DATE = "2015-01-01"
END_DATE = "2025-12-31"

STATIONS = {
    "Agartala": (23.8833, 91.2500),
    "New Delhi / Safdarjung": (28.5833, 77.2000),
    "Bombay / Santacruz": (19.1167, 72.8500),
    "Calcutta / Alipore": (22.5333, 88.3333),
    "Madras": (13.0667, 80.2500),
    "Bangalore": (12.9667, 77.5833),
    "Jaipur / Sanganer": (26.8167, 75.8000),
    "Lucknow": (26.8667, 80.9333),
    "Hyderabad Airport": (17.4500, 78.4667),
    "Poona": (18.5333, 73.8500)
}

EXPECTED_DATES = pd.date_range(START_DATE, END_DATE)
EXPECTED_DAYS = len(EXPECTED_DATES)

# Pause between successful requests.
REQUEST_DELAY = 15


def station_filename(name):
    return (
        name.lower()
        .replace(" / ", "_")
        .replace(" ", "_")
        + ".csv"
    )


def validate_station(df, name):
    required = [
        "date_of_record", "station_name",
        "avg_temp", "min_temp", "max_temp",
        "rainfall", "air_pressure", "wind_speed"
    ]

    if not set(required).issubset(df.columns):
        raise ValueError(f"{name}: Missing columns")

    dates = pd.to_datetime(df["date_of_record"])

    if (
        len(df) != EXPECTED_DAYS
        or dates.isna().any()
        or dates.duplicated().any()
        or not dates.sort_values().reset_index(drop=True).equals(
            pd.Series(EXPECTED_DATES)
        )
    ):
        raise ValueError(f"{name}: Incomplete date coverage")

    if not df["station_name"].eq(name).all():
        raise ValueError(f"{name}: Station mismatch")

    numeric = [
        "avg_temp", "min_temp", "max_temp",
        "rainfall", "air_pressure", "wind_speed"
    ]

    if df[numeric].isna().any().any():
        raise ValueError(f"{name}: Missing numerical values")

    if not (
        (df["min_temp"] <= df["avg_temp"])
        & (df["avg_temp"] <= df["max_temp"])
    ).all():
        raise ValueError(f"{name}: Invalid temperature order")

    if (df["rainfall"] < 0).any():
        raise ValueError(f"{name}: Negative precipitation")


def fetch_station(name, lat, lon):
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": [
            "temperature_2m_mean",
            "temperature_2m_min",
            "temperature_2m_max",
            "precipitation_sum"
        ],
        "hourly": [
            "pressure_msl",
            "wind_speed_10m"
        ],
        "timezone": "Asia/Kolkata",
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm"
    }

    response = requests.get(
        API_URL,
        params=params,
        timeout=180
    )

    if response.status_code == 429:
        retry_after = response.headers.get("Retry-After")
        raise RuntimeError(
            f"RATE_LIMIT: {retry_after or 'unspecified'}"
        )

    response.raise_for_status()
    data = response.json()

    daily = data["daily"]

    df = pd.DataFrame({
        "date_of_record": daily["time"],
        "station_name": name,
        "avg_temp": daily["temperature_2m_mean"],
        "min_temp": daily["temperature_2m_min"],
        "max_temp": daily["temperature_2m_max"],
        "rainfall": daily["precipitation_sum"],
        "latitude": data["latitude"],
        "longitude": data["longitude"],
        "elevation": data.get("elevation")
    })

    hourly = pd.DataFrame({
        "time": pd.to_datetime(data["hourly"]["time"]),
        "air_pressure": data["hourly"]["pressure_msl"],
        "wind_speed": data["hourly"]["wind_speed_10m"]
    })

    hourly["date_of_record"] = (
        hourly["time"].dt.strftime("%Y-%m-%d")
    )

    daily_hourly = (
        hourly.groupby("date_of_record")[
            ["air_pressure", "wind_speed"]
        ]
        .mean()
        .reset_index()
    )

    return df.merge(
        daily_hourly,
        on="date_of_record",
        how="left",
        validate="one_to_one"
    )


def main():
    frames = []

    print("\nRESUMABLE OPEN-METEO INGESTION")
    print("Period:", START_DATE, "to", END_DATE)

    for name, (lat, lon) in STATIONS.items():
        path = STATION_DIR / station_filename(name)

        if path.exists():
            try:
                cached = pd.read_csv(path)
                validate_station(cached, name)
                print(f"Cached: {name}")
                frames.append(cached)
                continue
            except ValueError:
                print(f"Invalid cache: {name}")
                path.unlink()

        print(f"Fetching: {name}", flush=True)

        try:
            df = fetch_station(name, lat, lon)
            validate_station(df, name)

            df.to_csv(path, index=False)
            frames.append(df)

            print(f"Saved: {name} ({len(df)} rows)")
            time.sleep(REQUEST_DELAY)

        except RuntimeError as error:
            if str(error).startswith("RATE_LIMIT:"):
                print(
                    "\nAPI rate limit reached. "
                    "Stopping without further requests."
                )
                print("Retry-After:", str(error).split(":", 1)[1])
                break
            raise

        except (requests.RequestException, ValueError, KeyError) as error:
            print(f"Failed: {name}: {error}")
            break

    if len(frames) != len(STATIONS):
        print(
            f"\nProgress saved: {len(frames)}/{len(STATIONS)} "
            "stations."
        )
        print("Combined dataset not generated yet.")
        return

    combined = pd.concat(frames, ignore_index=True)

    combined = combined.sort_values(
        ["station_name", "date_of_record"]
    ).reset_index(drop=True)

    output = DATA_DIR / "open_meteo_historical.csv"
    combined.to_csv(output, index=False)

    metadata = {
        "source": "Open-Meteo Historical Archive API",
        "endpoint": API_URL,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "stations": list(STATIONS),
        "records": len(combined),
        "generated_at": datetime.now(timezone.utc).isoformat()
    }

    with open(
        DATA_DIR / "historical_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\nHISTORICAL INGESTION COMPLETED")
    print("Stations:", len(STATIONS))
    print("Records:", len(combined))
    print("Saved:", output)


if __name__ == "__main__":
    main()
