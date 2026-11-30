"""Pydantic v2 request and response schemas for NEUROTRACE X."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator


MEDICAL_DISCLAIMER = (
    "RESEARCH PROTOTYPE ONLY: NEUROTRACE X is a non-clinical biomedical signal-processing "
    "and screening-support research prototype. Outputs are statistical pattern indicators, "
    "NOT a medical diagnosis, and cannot replace neurological examination by a qualified clinician."
)


class ShapFeatureContribution(BaseModel):
    feature: str
    value: float
    shap_value: float
    direction: Literal["increases_pattern_score", "decreases_pattern_score", "neutral"]


class ModalityPredictionBlock(BaseModel):
    modality: Literal["voice", "handwriting", "gait", "fusion"]
    available: bool
    workflow_type: str
    model_used: str | None = None
    model_version: str | None = None
    model_status: Literal["trained_and_loaded", "feature_extraction_only", "unavailable"]
    raw_score: float | None = Field(default=None, ge=0.0, le=1.0)
    calibrated_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    is_calibrated: bool = False
    classification_label: str | None = None
    quality_score: float = Field(ge=0.0, le=100.0)
    quality_status: Literal["good", "fair", "poor", "invalid"]
    warnings: list[str] = Field(default_factory=list)
    shap_explanations: list[ShapFeatureContribution] = Field(default_factory=list)


class VoiceAnalyzeResponse(BaseModel):
    assessment_id: str
    subject_code: str
    created_at: datetime
    workflow_type: Literal["raw_audio", "tabular_uci"]
    audio_duration_sec: float | None = None
    sample_rate_hz: int | None = None
    silence_ratio: float | None = None
    snr_db: float | None = None
    extracted_features: dict[str, float]
    prediction: ModalityPredictionBlock
    processing_ms: float
    raw_recording_retained: bool = False
    disclaimer: str = MEDICAL_DISCLAIMER


class VoiceTabularRequest(BaseModel):
    subject_code: str = Field(default="PARTICIPANT-001", min_length=2, max_length=48)
    features: dict[str, float] = Field(..., description="UCI Parkinson's voice feature dictionary")
    notes: str | None = Field(default=None, max_length=500)


class StrokePoint(BaseModel):
    x: float
    y: float
    t: float = Field(..., ge=0.0, description="Timestamp in milliseconds from stroke start")
    event: Literal["down", "move", "up"] = "move"
    pressure: float | None = Field(default=None, ge=0.0, le=1.0)


class HandwritingAnalyzeRequest(BaseModel):
    subject_code: str = Field(default="PARTICIPANT-001", min_length=2, max_length=48)
    task_type: Literal["spiral", "line", "circle", "freehand"] = "spiral"
    canvas_width: int = Field(default=500, ge=100, le=2000)
    canvas_height: int = Field(default=500, ge=100, le=2000)
    points: list[StrokePoint] = Field(..., min_length=5, max_length=50000)
    image_base64: str | None = Field(default=None, description="Optional PNG data URL of drawn canvas")
    notes: str | None = Field(default=None, max_length=500)

    @field_validator("points")
    @classmethod
    def check_points_non_degenerate(cls, v: list[StrokePoint]) -> list[StrokePoint]:
        if len(v) < 5:
            raise ValueError("At least 5 trajectory points are required for kinematic analysis.")
        return v


class HandwritingAnalyzeResponse(BaseModel):
    assessment_id: str
    subject_code: str
    created_at: datetime
    task_type: str
    stroke_count: int
    point_count: int
    duration_sec: float
    extracted_features: dict[str, float]
    processed_preview_b64: str | None = None
    spectrum_summary: list[dict[str, float]] = Field(default_factory=list)
    prediction: ModalityPredictionBlock
    processing_ms: float
    disclaimer: str = MEDICAL_DISCLAIMER


class GaitTimelinePoint(BaseModel):
    time_sec: float
    left_knee_angle_deg: float | None = None
    right_knee_angle_deg: float | None = None
    left_ankle_y: float | None = None
    right_ankle_y: float | None = None
    hip_sway_x: float | None = None
    shoulder_tilt_deg: float | None = None


class GaitAnalyzeResponse(BaseModel):
    assessment_id: str
    subject_code: str
    created_at: datetime
    source_type: Literal["video_pose", "sensor_vgrf"]
    duration_sec: float
    fps: float | None = None
    frames_processed: int
    pose_detection_rate: float | None = None
    extracted_features: dict[str, float]
    timeline: list[GaitTimelinePoint] = Field(default_factory=list)
    skeleton_preview_b64: str | None = None
    calibration_note: str
    prediction: ModalityPredictionBlock
    processing_ms: float
    raw_recording_retained: bool = False
    disclaimer: str = MEDICAL_DISCLAIMER


class FusionAnalyzeRequest(BaseModel):
    subject_code: str = Field(default="PARTICIPANT-001", min_length=2, max_length=48)
    voice_assessment_id: str | None = None
    handwriting_assessment_id: str | None = None
    gait_assessment_id: str | None = None
    notes: str | None = Field(default=None, max_length=500)


class FusionAnalyzeResponse(BaseModel):
    assessment_id: str
    subject_code: str
    created_at: datetime
    fusion_status: Literal["available", "unavailable"]
    fusion_strategy: str
    unavailable_reason: str | None = None
    missing_data_explanation: str | None = None
    modalities_evaluated: list[str]
    independent_outputs: dict[str, ModalityPredictionBlock]
    modality_weights: dict[str, float] = Field(default_factory=dict)
    combined_score: float | None = None
    calibrated_probability: float | None = None
    is_calibrated: bool = False
    classification_label: str | None = None
    reliability_index: float | None = None
    disclaimer: str = MEDICAL_DISCLAIMER


class AssessmentSummaryItem(BaseModel):
    id: str
    subject_code: str
    assessment_type: str
    status: str
    voice_available: bool
    handwriting_available: bool
    gait_available: bool
    fusion_available: bool
    overall_quality_score: float | None = None
    primary_score: float | None = None
    primary_label: str | None = None
    model_version: str | None = None
    created_at: datetime


class AssessmentDetailResponse(BaseModel):
    id: str
    subject_code: str
    assessment_type: str
    status: str
    notes: str | None = None
    overall_quality_score: float | None = None
    created_at: datetime
    voice: dict[str, Any] | None = None
    handwriting: dict[str, Any] | None = None
    gait: dict[str, Any] | None = None
    fusion: dict[str, Any] | None = None
    disclaimer: str = MEDICAL_DISCLAIMER


class DashboardSummaryResponse(BaseModel):
    total_assessments: int
    assessments_by_type: dict[str, int]
    average_quality_score: float | None
    active_models_count: int
    modalities_ready: dict[str, bool]
    fusion_ready: bool
    fusion_readiness_note: str
    recent_assessments: list[AssessmentSummaryItem]
    longitudinal_series: list[dict[str, Any]]
    baseline_summary: dict[str, Any]
    model_alerts: list[dict[str, Any]] = Field(default_factory=list)
    disclaimer: str = MEDICAL_DISCLAIMER


class ModelStatusItem(BaseModel):
    modality: str
    workflow_name: str
    model_name: str
    model_version: str
    dataset_source: str
    dataset_version: str = "v1.0"
    approval_status: str = "approved_active"
    is_calibrated: bool
    is_active: bool
    metrics: dict[str, Any]
    calibration_metrics: dict[str, Any] | None = None
    feature_count: int
    trained_at: datetime
    notes: str | None = None


class LifecycleApproveRequest(BaseModel):
    actor: str = Field(default="admin", min_length=2, max_length=80)


class LifecycleRollbackRequest(BaseModel):
    actor: str = Field(default="admin", min_length=2, max_length=80)
    reason: str = Field(default="", max_length=300)


class ModelsStatusResponse(BaseModel):
    models: list[ModelStatusItem]
    modality_summary: dict[str, dict[str, Any]]
    fusion_policy: str


class ConsentRequest(BaseModel):
    subject_code: str = Field(default="PARTICIPANT-001", min_length=2, max_length=48)
    display_name: str = Field(default="Research Participant", max_length=120)
    age_band: str | None = Field(default=None, max_length=32)
    accepted: bool
    retain_raw_recordings: bool = False
    dpdp_notice_acknowledged: bool = True


class ConsentResponse(BaseModel):
    id: str
    subject_code: str
    consent_version: str
    accepted: bool
    retain_raw_recordings: bool
    dpdp_notice_acknowledged: bool
    consented_at: datetime
    revoked_at: datetime | None = None


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded"]
    app_name: str
    version: str
    database_connected: bool
    loaded_models: dict[str, bool]
    uptime_seconds: float
    timestamp: datetime
