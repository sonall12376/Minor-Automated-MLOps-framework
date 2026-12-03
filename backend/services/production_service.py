from backend.services.payload_adapter import normalize_run
import json
from datetime import datetime
from pathlib import Path

from fastapi import HTTPException
from sqlalchemy.orm import Session

from backend.models import ProductionBatch, DriftResult, FeatureDrift
from backend.schemas import ProductionRequest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_ROOT / "artifacts" / "pipeline_runs"



def create_demo_batch(db: Session, payload: ProductionRequest):

    run_id = payload.batch_name

    # Normalize old or new pipeline reports.
    try:
        data = normalize_run(run_id)

    except (FileNotFoundError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    # Prevent duplicate imports.
    existing = (
        db.query(ProductionBatch)
        .filter(ProductionBatch.batch_name == run_id)
        .first()
    )

    if existing:
        return existing

    try:
        batch = ProductionBatch(
            batch_name=data["run_id"],
            model_version=data["model_name"],
            record_count=data["record_count"],
            execution_time_sec=data["execution_time_sec"],
            is_drift_detected=data["is_drift_detected"],
            overall_psi_score=data["overall_psi_score"],
            health_score=None,
            status=data["status"],
            run_timestamp=data["run_timestamp"]
        )

        db.add(batch)
        db.flush()

        drift_result = DriftResult(
            batch_id=batch.batch_id,
            metric_name="PSI",
            metric_value=data["overall_psi_score"],
            threshold=0.25,
            status=data["decision"],
            report_path=data["payload_path"]
        )

        db.add(drift_result)
        db.flush()

        feature_rows = []

        for feature in data["feature_rows"]:
            feature_rows.append(
                FeatureDrift(
                    result_id=drift_result.result_id,
                    feature_name=feature["feature_name"],
                    data_type=feature["data_type"],
                    psi_score=feature["psi_score"],
                    ks_p_value=feature["ks_p_value"],
                    drift_status=feature["drift_status"],
                    baseline_mean=feature["baseline_mean"],
                    batch_mean=feature["batch_mean"]
                )
            )

        db.add_all(feature_rows)
        db.commit()
        db.refresh(batch)

        return batch

    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Pipeline run import failed. Check server logs."
        )
