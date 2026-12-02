from datetime import datetime
from uuid import UUID
from pydantic import BaseModel, Field

class ProductionRequest(BaseModel):
    batch_name: str = Field(min_length=1, max_length=100)
class ProductionResponse(BaseModel):
    batch_id: UUID
    batch_name: str
    model_version: str
    record_count: int
    is_drift_detected: bool
    overall_psi_score: float
    health_score: float | None = None
    status: str
    run_timestamp: datetime
    model_config = {"from_attributes": True}

class FeatureDriftResponse(BaseModel):
    feature_name: str
    data_type: str
    psi_score: float
    ks_p_value: float | None
    drift_status: str
    baseline_mean: float | None
    batch_mean: float | None
    model_config = {"from_attributes": True}

class DriftResponse(BaseModel):
    batch_id: UUID
    overall_psi_score: float
    is_drift_detected: bool
    health_score: float | None = None
    decision: str | None = None
    features: list[FeatureDriftResponse]

class HistoryItem(BaseModel):
    batch_id: UUID
    batch_name: str
    model_version: str
    run_timestamp: datetime
    record_count: int
    overall_psi_score: float
    is_drift_detected: bool
    health_score: float | None = None
    status: str
    model_config = {"from_attributes": True}
