"""SQLAlchemy ORM models mapping to NEUROTRACE X database schema."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def _uuid() -> str:
    return str(uuid.uuid4())


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    subject_code: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    display_name: Mapped[str] = mapped_column(String(120), nullable=False, default="Research Participant")
    age_band: Mapped[str | None] = mapped_column(String(32), nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow)

    consents: Mapped[list["ConsentRecord"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    assessments: Mapped[list["Assessment"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class ConsentRecord(Base):
    __tablename__ = "consent_records"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    consent_version: Mapped[str] = mapped_column(String(64), nullable=False, default="v1.0-dpdp-research")
    accepted: Mapped[bool] = mapped_column(Boolean, nullable=False)
    retain_raw_recordings: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    dpdp_notice_acknowledged: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    purpose_scope: Mapped[str] = mapped_column(String(120), nullable=False, default="non_clinical_biomedical_research_screening")
    consented_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    user: Mapped["User"] = relationship(back_populates="consents")


class Assessment(Base):
    __tablename__ = "assessments"
    __table_args__ = (
        Index("ix_assessments_user_created", "user_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    assessment_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="completed")
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    voice_available: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    handwriting_available: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    gait_available: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    fusion_available: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    overall_quality_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow, index=True)

    user: Mapped["User"] = relationship(back_populates="assessments")
    voice_result: Mapped["VoiceResult | None"] = relationship(
        back_populates="assessment", uselist=False, cascade="all, delete-orphan"
    )
    handwriting_result: Mapped["HandwritingResult | None"] = relationship(
        back_populates="assessment", uselist=False, cascade="all, delete-orphan"
    )
    gait_result: Mapped["GaitResult | None"] = relationship(
        back_populates="assessment", uselist=False, cascade="all, delete-orphan"
    )
    fusion_result: Mapped["FusionResult | None"] = relationship(
        back_populates="assessment", uselist=False, cascade="all, delete-orphan"
    )
    history_entries: Mapped[list["AssessmentHistory"]] = relationship(
        back_populates="assessment", cascade="all, delete-orphan"
    )


class VoiceResult(Base):
    __tablename__ = "voice_results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    assessment_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("assessments.id", ondelete="CASCADE"), unique=True, nullable=False, index=True
    )
    workflow_type: Mapped[str] = mapped_column(String(32), nullable=False)
    audio_duration_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    sample_rate_hz: Mapped[int | None] = mapped_column(Integer, nullable=True)
    quality_score: Mapped[float] = mapped_column(Float, nullable=False)
    quality_status: Mapped[str] = mapped_column(String(32), nullable=False)
    silence_ratio: Mapped[float | None] = mapped_column(Float, nullable=True)
    snr_db: Mapped[float | None] = mapped_column(Float, nullable=True)
    extracted_features_json: Mapped[str] = mapped_column(Text, nullable=False)
    model_name: Mapped[str | None] = mapped_column(String(64), nullable=True)
    model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    raw_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    calibrated_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_calibrated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    classification_label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    shap_explanation_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    warnings_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    processing_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)

    assessment: Mapped["Assessment"] = relationship(back_populates="voice_result")


class HandwritingResult(Base):
    __tablename__ = "handwriting_results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    assessment_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("assessments.id", ondelete="CASCADE"), unique=True, nullable=False, index=True
    )
    task_type: Mapped[str] = mapped_column(String(32), nullable=False)
    stroke_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    point_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    duration_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    quality_score: Mapped[float] = mapped_column(Float, nullable=False)
    quality_status: Mapped[str] = mapped_column(String(32), nullable=False)
    extracted_features_json: Mapped[str] = mapped_column(Text, nullable=False)
    model_name: Mapped[str | None] = mapped_column(String(64), nullable=True)
    model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    raw_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    calibrated_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_calibrated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    classification_label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    shap_explanation_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    processed_preview_b64: Mapped[str | None] = mapped_column(Text, nullable=True)
    warnings_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    processing_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)

    assessment: Mapped["Assessment"] = relationship(back_populates="handwriting_result")


class GaitResult(Base):
    __tablename__ = "gait_results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    assessment_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("assessments.id", ondelete="CASCADE"), unique=True, nullable=False, index=True
    )
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    duration_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    fps: Mapped[float | None] = mapped_column(Float, nullable=True)
    frames_processed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    pose_detection_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    quality_score: Mapped[float] = mapped_column(Float, nullable=False)
    quality_status: Mapped[str] = mapped_column(String(32), nullable=False)
    extracted_features_json: Mapped[str] = mapped_column(Text, nullable=False)
    timeline_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    model_name: Mapped[str | None] = mapped_column(String(64), nullable=True)
    model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    raw_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    calibrated_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_calibrated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    classification_label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    shap_explanation_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    warnings_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    processing_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)

    assessment: Mapped["Assessment"] = relationship(back_populates="gait_result")


class FusionResult(Base):
    __tablename__ = "fusion_results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    assessment_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("assessments.id", ondelete="CASCADE"), unique=True, nullable=False, index=True
    )
    fusion_status: Mapped[str] = mapped_column(String(32), nullable=False)
    fusion_strategy: Mapped[str] = mapped_column(String(64), nullable=False)
    unavailable_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    modalities_used_json: Mapped[str] = mapped_column(Text, nullable=False)
    modality_weights_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    combined_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    calibrated_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_calibrated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    classification_label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    reliability_index: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    explanation_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)

    assessment: Mapped["Assessment"] = relationship(back_populates="fusion_result")


class ModelRegistry(Base):
    __tablename__ = "model_registry"
    __table_args__ = (
        Index("ix_model_registry_modality_active", "modality", "is_active"),
        Index("ix_model_registry_workflow_ver", "workflow_name", "model_version"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    modality: Mapped[str] = mapped_column(String(32), nullable=False)
    workflow_name: Mapped[str] = mapped_column(String(64), nullable=False)
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    dataset_source: Mapped[str] = mapped_column(String(128), nullable=False)
    dataset_version: Mapped[str] = mapped_column(String(64), nullable=False, default="v1.0")
    artifact_path: Mapped[str] = mapped_column(String(256), nullable=False)
    feature_schema_json: Mapped[str] = mapped_column(Text, nullable=False)
    metrics_json: Mapped[str] = mapped_column(Text, nullable=False)
    calibration_metrics_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_calibrated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    approval_status: Mapped[str] = mapped_column(String(32), nullable=False, default="approved_active")
    approved_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    parent_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    passed_gates: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    gate_summary_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    comparison_metrics_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    feature_baselines_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)


class ModelMonitoringEvent(Base):
    __tablename__ = "model_monitoring_events"
    __table_args__ = (
        Index("ix_monitoring_workflow_time", "workflow_name", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    workflow_name: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    assessment_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    input_quality_score: Mapped[float] = mapped_column(Float, nullable=False)
    missing_feature_ratio: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    drift_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    out_of_range_ratio: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    prediction_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    drift_flagged: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    degradation_flagged: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    flag_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    top_drifted_features_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)


class ModelLifecycleAudit(Base):
    __tablename__ = "model_lifecycle_audit"
    __table_args__ = (
        Index("ix_lifecycle_audit_workflow", "workflow_name", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    workflow_name: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    action: Mapped[str] = mapped_column(String(48), nullable=False)
    actor: Mapped[str] = mapped_column(String(64), nullable=False, default="system")
    dataset_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    consent_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    ground_truth_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    details_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)


class AssessmentHistory(Base):
    __tablename__ = "assessment_history"
    __table_args__ = (
        Index("ix_history_user_modality", "user_id", "modality", "recorded_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    assessment_id: Mapped[str] = mapped_column(String(36), ForeignKey("assessments.id", ondelete="CASCADE"), nullable=False)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
    modality: Mapped[str] = mapped_column(String(32), nullable=False)
    quality_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_output_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    key_biomarker_name: Mapped[str | None] = mapped_column(String(64), nullable=True)
    key_biomarker_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    baseline_delta: Mapped[float | None] = mapped_column(Float, nullable=True)
    measurement_change_note: Mapped[str | None] = mapped_column(Text, nullable=True)

    assessment: Mapped["Assessment"] = relationship(back_populates="history_entries")
