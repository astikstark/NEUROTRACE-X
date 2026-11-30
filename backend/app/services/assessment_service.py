"""
Assessment Persistence, Personal Baseline Comparison, Longitudinal Monitoring,
Consent Management, and DPDP Deletion Service.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import desc, func
from sqlalchemy.orm import Session, joinedload

from app.models.db_models import (
    Assessment,
    AssessmentHistory,
    ConsentRecord,
    FusionResult,
    GaitResult,
    HandwritingResult,
    ModelRegistry,
    User,
    VoiceResult,
)
from app.schemas.assessments import (
    AssessmentDetailResponse,
    AssessmentSummaryItem,
    MEDICAL_DISCLAIMER,
    ModalityPredictionBlock,
)


def get_or_create_user(db: Session, subject_code: str) -> User:
    user = db.query(User).filter(User.subject_code == subject_code).first()
    if user is None:
        user = User(subject_code=subject_code, display_name=f"Participant {subject_code}")
        db.add(user)
        db.flush()
    return user


def _compute_baseline_delta(
    db: Session,
    user_id: str,
    modality: str,
    key_biomarker_name: str,
    current_value: float | None,
) -> tuple[float | None, str]:
    """Compare current physical biomarker measurement against participant's earliest valid baseline."""
    if current_value is None:
        return None, "No physical biomarker available for baseline comparison."

    earliest = (
        db.query(AssessmentHistory)
        .filter(
            AssessmentHistory.user_id == user_id,
            AssessmentHistory.modality == modality,
            AssessmentHistory.key_biomarker_name == key_biomarker_name,
            AssessmentHistory.key_biomarker_value.isnot(None),
        )
        .order_by(AssessmentHistory.recorded_at.asc())
        .first()
    )
    if earliest is None or earliest.key_biomarker_value is None:
        return 0.0, (
            f"Initial baseline established for {key_biomarker_name}={current_value:.4f}. "
            "Measured signal change vs. model prediction variance will be tracked in future sessions."
        )

    delta = round(float(current_value) - float(earliest.key_biomarker_value), 5)
    note = (
        f"Measured biomarker delta from baseline ({earliest.key_biomarker_value:.4f} -> {current_value:.4f}, "
        f"delta={delta:+.4f}). Reflects signal measurement variance, NOT clinically established progression."
    )
    return delta, note


def save_voice_assessment(
    db: Session,
    subject_code: str,
    workflow_type: str,
    duration_sec: float | None,
    sample_rate_hz: int | None,
    silence_ratio: float | None,
    snr_db: float | None,
    features: dict[str, float],
    prediction: ModalityPredictionBlock,
    processing_ms: float,
    notes: str | None = None,
) -> Assessment:
    user = get_or_create_user(db, subject_code)
    assessment = Assessment(
        user_id=user.id,
        assessment_type="voice",
        status="completed",
        notes=notes,
        voice_available=True,
        overall_quality_score=prediction.quality_score,
    )
    db.add(assessment)
    db.flush()

    vr = VoiceResult(
        assessment_id=assessment.id,
        workflow_type=workflow_type,
        audio_duration_sec=duration_sec,
        sample_rate_hz=sample_rate_hz,
        quality_score=prediction.quality_score,
        quality_status=prediction.quality_status,
        silence_ratio=silence_ratio,
        snr_db=snr_db,
        extracted_features_json=json.dumps(features),
        model_name=prediction.model_used,
        model_version=prediction.model_version,
        raw_score=prediction.raw_score,
        calibrated_probability=prediction.calibrated_probability,
        is_calibrated=prediction.is_calibrated,
        classification_label=prediction.classification_label,
        shap_explanation_json=json.dumps([s.model_dump() for s in prediction.shap_explanations]),
        warnings_json=json.dumps(prediction.warnings),
        processing_ms=processing_ms,
    )
    db.add(vr)

    biomarker_name = "jitter_local_pct" if "jitter_local_pct" in features else next(iter(features), "voice_metric")
    biomarker_val = features.get(biomarker_name)
    delta, note = _compute_baseline_delta(db, user.id, "voice", biomarker_name, biomarker_val)

    hist = AssessmentHistory(
        user_id=user.id,
        assessment_id=assessment.id,
        modality="voice",
        quality_score=prediction.quality_score,
        model_output_score=prediction.raw_score,
        model_version=prediction.model_version,
        key_biomarker_name=biomarker_name,
        key_biomarker_value=biomarker_val,
        baseline_delta=delta,
        measurement_change_note=note,
    )
    db.add(hist)
    db.commit()
    db.refresh(assessment)
    return assessment


def save_handwriting_assessment(
    db: Session,
    subject_code: str,
    task_type: str,
    stroke_count: int,
    point_count: int,
    duration_sec: float,
    features: dict[str, float],
    processed_preview_b64: str,
    prediction: ModalityPredictionBlock,
    processing_ms: float,
    notes: str | None = None,
) -> Assessment:
    user = get_or_create_user(db, subject_code)
    assessment = Assessment(
        user_id=user.id,
        assessment_type="handwriting",
        status="completed",
        notes=notes,
        handwriting_available=True,
        overall_quality_score=prediction.quality_score,
    )
    db.add(assessment)
    db.flush()

    hr = HandwritingResult(
        assessment_id=assessment.id,
        task_type=task_type,
        stroke_count=stroke_count,
        point_count=point_count,
        duration_sec=duration_sec,
        quality_score=prediction.quality_score,
        quality_status=prediction.quality_status,
        extracted_features_json=json.dumps(features),
        model_name=prediction.model_used,
        model_version=prediction.model_version,
        raw_score=prediction.raw_score,
        calibrated_probability=prediction.calibrated_probability,
        is_calibrated=prediction.is_calibrated,
        classification_label=prediction.classification_label,
        shap_explanation_json=json.dumps([s.model_dump() for s in prediction.shap_explanations]),
        processed_preview_b64=processed_preview_b64,
        warnings_json=json.dumps(prediction.warnings),
        processing_ms=processing_ms,
    )
    db.add(hr)

    biomarker_name = "spiral_regularity"
    biomarker_val = features.get(biomarker_name)
    delta, note = _compute_baseline_delta(db, user.id, "handwriting", biomarker_name, biomarker_val)

    hist = AssessmentHistory(
        user_id=user.id,
        assessment_id=assessment.id,
        modality="handwriting",
        quality_score=prediction.quality_score,
        model_output_score=prediction.raw_score,
        model_version=prediction.model_version,
        key_biomarker_name=biomarker_name,
        key_biomarker_value=biomarker_val,
        baseline_delta=delta,
        measurement_change_note=note,
    )
    db.add(hist)
    db.commit()
    db.refresh(assessment)
    return assessment


def save_gait_assessment(
    db: Session,
    subject_code: str,
    source_type: str,
    duration_sec: float,
    fps: float | None,
    frames_processed: int,
    pose_detection_rate: float | None,
    features: dict[str, float],
    timeline: list[dict[str, Any]],
    prediction: ModalityPredictionBlock,
    processing_ms: float,
    notes: str | None = None,
) -> Assessment:
    user = get_or_create_user(db, subject_code)
    assessment = Assessment(
        user_id=user.id,
        assessment_type="gait",
        status="completed",
        notes=notes,
        gait_available=True,
        overall_quality_score=prediction.quality_score,
    )
    db.add(assessment)
    db.flush()

    gr = GaitResult(
        assessment_id=assessment.id,
        source_type=source_type,
        duration_sec=duration_sec,
        fps=fps,
        frames_processed=frames_processed,
        pose_detection_rate=pose_detection_rate,
        quality_score=prediction.quality_score,
        quality_status=prediction.quality_status,
        extracted_features_json=json.dumps(features),
        timeline_json=json.dumps(timeline),
        model_name=prediction.model_used,
        model_version=prediction.model_version,
        raw_score=prediction.raw_score,
        calibrated_probability=prediction.calibrated_probability,
        is_calibrated=prediction.is_calibrated,
        classification_label=prediction.classification_label,
        shap_explanation_json=json.dumps([s.model_dump() for s in prediction.shap_explanations]),
        warnings_json=json.dumps(prediction.warnings),
        processing_ms=processing_ms,
    )
    db.add(gr)

    biomarker_name = (
        "knee_symmetry_index"
        if "knee_symmetry_index" in features
        else "estimated_cadence_steps_per_min"
    )
    biomarker_val = features.get(biomarker_name)
    delta, note = _compute_baseline_delta(db, user.id, "gait", biomarker_name, biomarker_val)

    hist = AssessmentHistory(
        user_id=user.id,
        assessment_id=assessment.id,
        modality="gait",
        quality_score=prediction.quality_score,
        model_output_score=prediction.raw_score,
        model_version=prediction.model_version,
        key_biomarker_name=biomarker_name,
        key_biomarker_value=biomarker_val,
        baseline_delta=delta,
        measurement_change_note=note,
    )
    db.add(hist)
    db.commit()
    db.refresh(assessment)
    return assessment


def save_multimodal_fusion_assessment(
    db: Session,
    subject_code: str,
    voice_rec: VoiceResult | None,
    handwriting_rec: HandwritingResult | None,
    gait_rec: GaitResult | None,
    fusion_output: dict[str, Any],
    notes: str | None = None,
) -> Assessment:
    user = get_or_create_user(db, subject_code)
    q_scores = [
        r.quality_score
        for r in (voice_rec, handwriting_rec, gait_rec)
        if r is not None
    ]
    overall_q = round(sum(q_scores) / len(q_scores), 2) if q_scores else 0.0
    fusion_ok = fusion_output.get("fusion_status") == "available"

    assessment = Assessment(
        user_id=user.id,
        assessment_type="multimodal",
        status="completed",
        notes=notes,
        voice_available=voice_rec is not None,
        handwriting_available=handwriting_rec is not None,
        gait_available=gait_rec is not None,
        fusion_available=fusion_ok,
        overall_quality_score=overall_q,
    )
    db.add(assessment)
    db.flush()

    # Copy linked modality snapshots into the multimodal assessment so it is self-contained
    if voice_rec is not None:
        db.add(
            VoiceResult(
                assessment_id=assessment.id,
                workflow_type=voice_rec.workflow_type,
                audio_duration_sec=voice_rec.audio_duration_sec,
                sample_rate_hz=voice_rec.sample_rate_hz,
                quality_score=voice_rec.quality_score,
                quality_status=voice_rec.quality_status,
                silence_ratio=voice_rec.silence_ratio,
                snr_db=voice_rec.snr_db,
                extracted_features_json=voice_rec.extracted_features_json,
                model_name=voice_rec.model_name,
                model_version=voice_rec.model_version,
                raw_score=voice_rec.raw_score,
                calibrated_probability=voice_rec.calibrated_probability,
                is_calibrated=voice_rec.is_calibrated,
                classification_label=voice_rec.classification_label,
                shap_explanation_json=voice_rec.shap_explanation_json,
                warnings_json=voice_rec.warnings_json,
                processing_ms=voice_rec.processing_ms,
            )
        )
    if handwriting_rec is not None:
        db.add(
            HandwritingResult(
                assessment_id=assessment.id,
                task_type=handwriting_rec.task_type,
                stroke_count=handwriting_rec.stroke_count,
                point_count=handwriting_rec.point_count,
                duration_sec=handwriting_rec.duration_sec,
                quality_score=handwriting_rec.quality_score,
                quality_status=handwriting_rec.quality_status,
                extracted_features_json=handwriting_rec.extracted_features_json,
                model_name=handwriting_rec.model_name,
                model_version=handwriting_rec.model_version,
                raw_score=handwriting_rec.raw_score,
                calibrated_probability=handwriting_rec.calibrated_probability,
                is_calibrated=handwriting_rec.is_calibrated,
                classification_label=handwriting_rec.classification_label,
                shap_explanation_json=handwriting_rec.shap_explanation_json,
                processed_preview_b64=handwriting_rec.processed_preview_b64,
                warnings_json=handwriting_rec.warnings_json,
                processing_ms=handwriting_rec.processing_ms,
            )
        )
    if gait_rec is not None:
        db.add(
            GaitResult(
                assessment_id=assessment.id,
                source_type=gait_rec.source_type,
                duration_sec=gait_rec.duration_sec,
                fps=gait_rec.fps,
                frames_processed=gait_rec.frames_processed,
                pose_detection_rate=gait_rec.pose_detection_rate,
                quality_score=gait_rec.quality_score,
                quality_status=gait_rec.quality_status,
                extracted_features_json=gait_rec.extracted_features_json,
                timeline_json=gait_rec.timeline_json,
                model_name=gait_rec.model_name,
                model_version=gait_rec.model_version,
                raw_score=gait_rec.raw_score,
                calibrated_probability=gait_rec.calibrated_probability,
                is_calibrated=gait_rec.is_calibrated,
                classification_label=gait_rec.classification_label,
                shap_explanation_json=gait_rec.shap_explanation_json,
                warnings_json=gait_rec.warnings_json,
                processing_ms=gait_rec.processing_ms,
            )
        )

    fr = FusionResult(
        assessment_id=assessment.id,
        fusion_status=fusion_output["fusion_status"],
        fusion_strategy=fusion_output["fusion_strategy"],
        unavailable_reason=fusion_output.get("unavailable_reason"),
        modalities_used_json=json.dumps(fusion_output.get("modalities_evaluated", [])),
        modality_weights_json=json.dumps(fusion_output.get("modality_weights", {})),
        combined_score=fusion_output.get("combined_score"),
        calibrated_probability=fusion_output.get("calibrated_probability"),
        is_calibrated=bool(fusion_output.get("is_calibrated", False)),
        classification_label=fusion_output.get("classification_label"),
        reliability_index=fusion_output.get("reliability_index"),
        model_version=fusion_output.get("model_version"),
        explanation_json=json.dumps(
            {"missing_data_explanation": fusion_output.get("missing_data_explanation")}
        ),
    )
    db.add(fr)
    db.commit()
    db.refresh(assessment)
    return assessment


def _result_to_dict(obj: Any) -> dict[str, Any] | None:
    if obj is None:
        return None
    out: dict[str, Any] = {}
    for col in obj.__table__.columns:
        val = getattr(obj, col.name)
        if col.name.endswith("_json") and isinstance(val, str):
            clean_key = col.name[:-5]
            try:
                out[clean_key] = json.loads(val)
            except Exception:
                out[clean_key] = val
        elif isinstance(val, datetime):
            out[col.name] = val.isoformat()
        else:
            out[col.name] = val
    # Map friendly aliases for report/UI consistency
    if "shap_explanation" in out:
        out["shap_explanations"] = out["shap_explanation"]
    return out


def assessment_to_summary(a: Assessment) -> AssessmentSummaryItem:
    primary_score: float | None = None
    primary_label: str | None = None
    model_version: str | None = None

    if a.assessment_type == "multimodal":
        if a.fusion_result and a.fusion_result.fusion_status == "available":
            primary_score = a.fusion_result.combined_score
            primary_label = a.fusion_result.classification_label
            model_version = a.fusion_result.model_version
        else:
            primary_score = None
            primary_label = "fusion_unavailable_independent_only"
            model_version = "independent-modalities"
    elif a.voice_result:
        primary_score = a.voice_result.raw_score
        primary_label = a.voice_result.classification_label
        model_version = a.voice_result.model_version
    elif a.handwriting_result:
        primary_score = a.handwriting_result.raw_score
        primary_label = a.handwriting_result.classification_label
        model_version = a.handwriting_result.model_version
    elif a.gait_result:
        primary_score = a.gait_result.raw_score
        primary_label = a.gait_result.classification_label
        model_version = a.gait_result.model_version

    return AssessmentSummaryItem(
        id=a.id,
        subject_code=a.user.subject_code if a.user else "UNKNOWN",
        assessment_type=a.assessment_type,
        status=a.status,
        voice_available=a.voice_available,
        handwriting_available=a.handwriting_available,
        gait_available=a.gait_available,
        fusion_available=a.fusion_available,
        overall_quality_score=a.overall_quality_score,
        primary_score=primary_score,
        primary_label=primary_label,
        model_version=model_version,
        created_at=a.created_at,
    )


def get_assessment_detail(db: Session, assessment_id: str) -> AssessmentDetailResponse | None:
    a = (
        db.query(Assessment)
        .options(
            joinedload(Assessment.user),
            joinedload(Assessment.voice_result),
            joinedload(Assessment.handwriting_result),
            joinedload(Assessment.gait_result),
            joinedload(Assessment.fusion_result),
        )
        .filter(Assessment.id == assessment_id)
        .first()
    )
    if a is None:
        return None
    return AssessmentDetailResponse(
        id=a.id,
        subject_code=a.user.subject_code if a.user else "UNKNOWN",
        assessment_type=a.assessment_type,
        status=a.status,
        notes=a.notes,
        overall_quality_score=a.overall_quality_score,
        created_at=a.created_at,
        voice=_result_to_dict(a.voice_result),
        handwriting=_result_to_dict(a.handwriting_result),
        gait=_result_to_dict(a.gait_result),
        fusion=_result_to_dict(a.fusion_result),
        disclaimer=MEDICAL_DISCLAIMER,
    )


def sync_model_registry(db: Session, records: list[dict[str, Any]]) -> None:
    """Persist active trained model metadata in model_registry table."""
    db.query(ModelRegistry).update({ModelRegistry.is_active: False})
    for rec in records:
        existing = (
            db.query(ModelRegistry)
            .filter(
                ModelRegistry.workflow_name == rec["workflow_name"],
                ModelRegistry.model_version == rec["model_version"],
            )
            .first()
        )
        if existing is None:
            existing = ModelRegistry(
                modality=rec["modality"],
                workflow_name=rec["workflow_name"],
                model_name=rec["model_name"],
                model_version=rec["model_version"],
                dataset_source=rec["dataset_source"],
                artifact_path=rec["artifact_path"],
                feature_schema_json=json.dumps(rec["feature_schema"]),
                metrics_json=json.dumps(rec["metrics"]),
                calibration_metrics_json=json.dumps(rec.get("calibration_metrics") or {}),
                is_calibrated=bool(rec.get("is_calibrated", False)),
                is_active=True,
                notes=rec.get("notes"),
            )
            db.add(existing)
        else:
            existing.is_active = True
            existing.metrics_json = json.dumps(rec["metrics"])
            existing.calibration_metrics_json = json.dumps(rec.get("calibration_metrics") or {})
            existing.is_calibrated = bool(rec.get("is_calibrated", False))
            existing.notes = rec.get("notes")
    db.commit()


def get_longitudinal_series(
    db: Session, subject_code: str | None = None, limit: int = 50
) -> list[dict[str, Any]]:
    q = db.query(AssessmentHistory).join(User, AssessmentHistory.user_id == User.id)
    if subject_code:
        q = q.filter(User.subject_code == subject_code)
    rows = q.order_by(AssessmentHistory.recorded_at.asc()).limit(limit).all()
    return [
        {
            "id": r.id,
            "assessment_id": r.assessment_id,
            "recorded_at": r.recorded_at.isoformat(),
            "modality": r.modality,
            "quality_score": r.quality_score,
            "model_output_score": r.model_output_score,
            "model_version": r.model_version,
            "key_biomarker_name": r.key_biomarker_name,
            "key_biomarker_value": r.key_biomarker_value,
            "baseline_delta": r.baseline_delta,
            "measurement_change_note": r.measurement_change_note,
        }
        for r in rows
    ]


def get_baseline_summary(db: Session, subject_code: str | None = None) -> dict[str, Any]:
    """Summarize earliest physical biomarker baselines and latest deltas per modality."""
    summary: dict[str, Any] = {}
    for modality in ("voice", "handwriting", "gait"):
        q = (
            db.query(AssessmentHistory)
            .join(User, AssessmentHistory.user_id == User.id)
            .filter(AssessmentHistory.modality == modality)
        )
        if subject_code:
            q = q.filter(User.subject_code == subject_code)
        rows = q.order_by(AssessmentHistory.recorded_at.asc()).all()
        if not rows:
            summary[modality] = {"established": False, "sessions": 0}
        else:
            first, latest = rows[0], rows[-1]
            summary[modality] = {
                "established": True,
                "sessions": len(rows),
                "biomarker": first.key_biomarker_name,
                "baseline_value": first.key_biomarker_value,
                "latest_value": latest.key_biomarker_value,
                "baseline_delta": latest.baseline_delta,
                "latest_model_score": latest.model_output_score,
                "latest_quality": latest.quality_score,
            }
    return summary
