
from pathlib import Path
import json
import re

from fastapi import APIRouter, HTTPException

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INCIDENT_DIR = PROJECT_ROOT / "artifacts" / "incidents"

router = APIRouter(tags=["Incident Manager"])


def load_incident(path):
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        raise HTTPException(
            status_code=500,
            detail="Unable to read incident report."
        )


# GET all generated incidents
@router.get("/incidents")
def get_all_incidents():
    if not INCIDENT_DIR.exists():
        return {
            "total_incidents": 0,
            "incidents": []
        }

    incident_files = sorted(
        INCIDENT_DIR.glob("INC-*.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True
    )

    incidents = [
        load_incident(path)
        for path in incident_files
    ]

    return {
        "total_incidents": len(incidents),
        "incidents": incidents
    }


# GET one incident by ID
@router.get("/incidents/{incident_id}")
def get_incident(incident_id: str):

    if not re.fullmatch(r"INC-[A-Za-z0-9_-]+", incident_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid incident ID."
        )

    incident_path = INCIDENT_DIR / f"{incident_id}.json"

    if not incident_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Incident not found."
        )

    incident = load_incident(incident_path)

    return incident
