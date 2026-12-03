
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Literal

from src.simulation.drift_simulator import simulate_drift


router = APIRouter(tags=["Drift Simulator"])


# --------------------------------------------------
# REQUEST SCHEMA
# --------------------------------------------------

class SimulationRequest(BaseModel):

    feature: Literal[
        "avg_temp",
        "min_temp",
        "max_temp"
    ] = "avg_temp"

    shift: float = Field(
        default=3.0,
        ge=-10,
        le=10
    )

    sample_size: int = Field(
        default=500,
        ge=100,
        le=5000
    )


# --------------------------------------------------
# SIMULATE DRIFT API
# --------------------------------------------------

@router.post("/simulate-drift")
def run_drift_simulation(request: SimulationRequest):

    try:

        result = simulate_drift(
            feature=request.feature,
            shift=request.shift,
            sample_size=request.sample_size,
            save=False
        )

        return result

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except FileNotFoundError:

        raise HTTPException(
            status_code=500,
            detail="Historical weather dataset not found."
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Simulation failed: {str(error)}"
        )
