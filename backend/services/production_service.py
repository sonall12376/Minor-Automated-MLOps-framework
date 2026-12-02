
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

    run_dir = RUNS_DIR / run_id
    payload_path = run_dir / "backend_payload.json"
    metadata_path = run_dir / "run_metadata.json"

    if not payload_path.is_file() or not metadata_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Archived pipeline run not found: {run_id}"
        )

    try:
        with open(payload_path, encoding="utf-8") as file:
            data = json.load(file)

        with open(metadata_path, encoding="utf-8") as file:
            metadata = json.load(file)

        if data.get("run_id") != run_id or metadata.get("run_id") != run_id:
            raise HTTPException(
                status_code=400,
                detail="Pipeline run ID does not match archived files."
            )

        if metadata.get("status") != "COMPLETED":
            raise HTTPException(
                status_code=400,
                detail="Only completed pipeline runs can be imported."
            )

        existing = (
            db.query(ProductionBatch)
            .filter(ProductionBatch.batch_name == run_id)
            .first()
        )

        if existing:
            return existing

        monitoring = data["monitoring"]
        decision = data["decision"]
        diagnosis = data["diagnosis"]
        feature_metrics = data["feature_metrics"]

        psi_values = [
            float(metrics["psi"])
            for metrics in feature_metrics.values()
        ]
        overall_psi = max(psi_values, default=0.0)

        batch = ProductionBatch(
            batch_name=run_id,
            model_version=data["model"]["name"],
            record_count=int(monitoring["production_records"]),
            execution_time_sec=float(metadata["execution_time_sec"]),
            is_drift_detected=(monitoring["psi_status"] != "No Drift"),
            overall_psi_score=overall_psi,
            health_score=None,
            status="COMPLETED",
            run_timestamp=datetime.fromisoformat(metadata["finished_at"])
        )

        db.add(batch)
        db.flush()

        drift_result = DriftResult(
            batch_id=batch.batch_id,
            metric_name="PSI",
            metric_value=overall_psi,
            threshold=0.25,
            status=decision["decision"].upper(),
            report_path=str(payload_path)
        )

        db.add(drift_result)
        db.flush()

        feature_rows = []

        for feature in diagnosis["feature_details"]:
            feature_rows.append(
                FeatureDrift(
                    result_id=drift_result.result_id,
                    feature_name=feature["feature"],
                    data_type="continuous",
                    psi_score=float(feature["psi"]),
                    ks_p_value=float(feature["ks_pvalue"]),
                    drift_status=(
                        feature["drift_status"].upper().replace(" ", "_")
                        if feature.get("confirmed_drift") is True
                        else "MANUAL_REVIEW"
                        ),
                    baseline_mean=None,
                    batch_mean=None
                )
            )

        db.add_all(feature_rows)
        db.commit()
        db.refresh(batch)

        return batch

    except HTTPException:
        db.rollback()
        raise

    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail=f"Pipeline run import failed: {str(exc)}"
        )
