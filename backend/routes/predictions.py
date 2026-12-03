
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException

from backend.services.payload_adapter import (
    NEW_RUNS_DIR,
    normalize_run
)

router = APIRouter(tags=["Predictions"])


@router.get("/predictions/latest")
def get_latest_predictions():

    if not NEW_RUNS_DIR.is_dir():
        raise HTTPException(
            status_code=404,
            detail="No Open-Meteo runs available."
        )

    runs = sorted(
        [
            path for path in NEW_RUNS_DIR.iterdir()
            if path.is_dir()
            and (path / "backend_payload.json").is_file()
        ],
        key=lambda path: path.name,
        reverse=True
    )

    for run_dir in runs:

        try:
            result = normalize_run(run_dir.name)
            predictions = result["predictions"]

            if not predictions.get("records"):
                continue

            return {
                "run_id": result["run_id"],
                "model": result["model_name"],
                "total_predictions": predictions[
                    "total_predictions"
                ],
                "predicted_rainy_cases": predictions[
                    "predicted_rainy_cases"
                ],
                "predictions": predictions["records"]
            }

        except (
            FileNotFoundError,
            ValueError,
            KeyError,
            TypeError
        ):
            continue

    raise HTTPException(
        status_code=404,
        detail="No valid archived prediction report found."
    )
