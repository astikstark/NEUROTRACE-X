"""FastAPI v1 endpoints for NEUROTRACE X."""

from __future__ import annotations

import io
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import APIRouter, Body, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import Response
from sqlalchemy import desc, text
from sqlalchemy.orm import Session, joinedload

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from app.core.security import (
    AUDIO_EXTENSIONS,
    VIDEO_EXTENSIONS,
    read_upload_limited,
    sanitize_subject_code,
    secure_temp_file,
    validate_upload_filename,
)
from app.database import get_db
from app.models.db_models import (
    Assessment,
    ConsentRecord,
    GaitResult,
    HandwritingResult,
    ModelRegistry,
    User,
    VoiceResult,
)
from app.schemas.assessments import (
    AssessmentDetailResponse,
    ConsentRequest,
    ConsentResponse,
    DashboardSummaryResponse,
    FusionAnalyzeRequest,
    FusionAnalyzeResponse,
    GaitAnalyzeResponse,
    HandwritingAnalyzeRequest,
    HandwritingAnalyzeResponse,
    HealthResponse,
    LifecycleApproveRequest,
    LifecycleRollbackRequest,
    MEDICAL_DISCLAIMER,
    ModalityPredictionBlock,
    ModelStatusItem,
    ModelsStatusResponse,
    VoiceAnalyzeResponse,
    VoiceTabularRequest,
)
from app.services.assessment_service import (
    assessment_to_summary,
    get_assessment_detail,
    get_baseline_summary,
    get_longitudinal_series,
    get_or_create_user,
    save_gait_assessment,
    save_handwriting_assessment,
    save_multimodal_fusion_assessment,
    save_voice_assessment,
)
from app.services.fusion_service import FusionEngine
from app.services.lifecycle_service import (
    approve_and_promote_version,
    get_lifecycle_overview,
    record_inference_monitoring,
    rollback_to_version,
    trigger_controlled_retraining,
)
from app.services.model_service import model_manager
from app.services.report_service import generate_assessment_pdf
from ml.feature_extraction.gait_features import GaitProcessingError, process_gait_video
from ml.feature_extraction.handwriting_features import (
    HandwritingProcessingError,
    process_handwriting_points,
)
from ml.feature_extraction.voice_features import AudioProcessingError, process_voice_file

router = APIRouter(prefix=settings.API_V1_PREFIX)
APP_START_TIME = time.time()
fusion_engine = FusionEngine()


def _log_assessment_monitoring(
    db: Session,
    default_workflow: str,
    assessment_id: str | None,
    features: dict[str, float],
    prediction: ModalityPredictionBlock,
) -> None:
    """Record inference quality & feature-drift telemetry without ever retraining."""
    matched_bundle = model_manager.get(default_workflow)
    if (
        matched_bundle is None
        or (prediction.model_version and matched_bundle.model_version != prediction.model_version)
    ):
        for b in model_manager.bundles.values():
            if prediction.model_version and b.model_version == prediction.model_version:
                matched_bundle = b
                break

    workflow_name = matched_bundle.workflow_key if matched_bundle else default_workflow
    model_version = prediction.model_version or (
        matched_bundle.model_version if matched_bundle else "feature-extraction-only"
    )
    record_inference_monitoring(
        db=db,
        workflow_name=workflow_name,
        model_version=model_version,
        assessment_id=assessment_id,
        features=features,
        feature_names=matched_bundle.feature_names if matched_bundle else [],
        feature_baselines=matched_bundle.feature_baselines if matched_bundle else None,
        quality_score=prediction.quality_score,
        prediction_score=prediction.raw_score,
    )


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    db_ok = False
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    return HealthResponse(
        status="healthy" if db_ok else "degraded",
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        database_connected=db_ok,
        loaded_models=model_manager.status_summary(),
        uptime_seconds=round(time.time() - APP_START_TIME, 2),
        timestamp=datetime.now(timezone.utc),
    )


@router.get("/models/status", response_model=ModelsStatusResponse, tags=["Models"])
def get_models_status(db: Session = Depends(get_db)) -> ModelsStatusResponse:
    rows = db.query(ModelRegistry).filter(ModelRegistry.is_active.is_(True)).all()
    items: list[ModelStatusItem] = []
    for r in rows:
        try:
            metrics = json.loads(r.metrics_json)
        except Exception:
            metrics = {}
        try:
            cal = json.loads(r.calibration_metrics_json) if r.calibration_metrics_json else None
        except Exception:
            cal = None
        try:
            schema = json.loads(r.feature_schema_json)
        except Exception:
            schema = []
        items.append(
            ModelStatusItem(
                modality=r.modality,
                workflow_name=r.workflow_name,
                model_name=r.model_name,
                model_version=r.model_version,
                dataset_source=r.dataset_source,
                dataset_version=r.dataset_version or "v1.0",
                approval_status=r.approval_status or "approved_active",
                is_calibrated=r.is_calibrated,
                is_active=r.is_active,
                metrics=metrics,
                calibration_metrics=cal,
                feature_count=len(schema),
                trained_at=r.trained_at,
                notes=r.notes,
            )
        )

    loaded = model_manager.status_summary()
    modality_summary = {
        "voice_raw": {
            "loaded": loaded["voice_raw"],
            "description": "Raw WAV acoustic classification trained on Figshare CC-BY-4.0 PD/HC sustained vowel recordings.",
        },
        "voice_uci": {
            "loaded": loaded["voice_uci"],
            "description": "Tabular acoustic feature classification trained on UCI ID 174 (separate feature schema).",
        },
        "voice_uci_470": {
            "loaded": loaded["voice_uci_470"],
            "description": "High-dimensional speech feature benchmark trained on UCI ID 470 (752 acoustic/wavelet descriptors across 252 subjects).",
        },
        "handwriting": {
            "loaded": loaded["handwriting"],
            "description": "Spiral & tablet kinematic/tremor classification trained on UCI ID 395 digitized tablet recordings.",
        },
        "gait_vgrf": {
            "loaded": loaded["gait_vgrf"],
            "description": "VGRF insole sensor gait classifier trained on PhysioNet gaitpdb (166 subjects).",
        },
        "gait_pose": {
            "loaded": loaded["gait_pose"],
            "description": "2D camera pose video classifier (feature extraction active; requires matched pose video labels for supervised classification).",
        },
        "fusion": {
            "loaded": fusion_engine.is_available,
            "description": "Multimodal late-fusion engine (strictly gated on participant-matched multimodal training data).",
        },
    }
    return ModelsStatusResponse(
        models=items,
        modality_summary=modality_summary,
        fusion_policy=(
            "Late fusion is executed ONLY when a validated model trained on participant-matched multimodal data is loaded. "
            "Otherwise independent modality outputs are displayed without fabricating a combined prediction."
        ),
    )


@router.post("/voice/analyze", response_model=VoiceAnalyzeResponse, tags=["Module A: Voice"])
async def analyze_voice_audio(
    file: UploadFile = File(...),
    subject_code: str = Form("PARTICIPANT-001"),
    notes: str | None = Form(None),
    db: Session = Depends(get_db),
) -> VoiceAnalyzeResponse:
    """
    Workflow B: Analyze raw uploaded or browser-recorded audio file (WAV/MP3/FLAC/M4A/OGG/WEBM).
    Temp files are automatically purged immediately after feature extraction.
    """
    t0 = time.perf_counter()
    clean_subject = sanitize_subject_code(subject_code)
    ext = validate_upload_filename(file.filename, AUDIO_EXTENSIONS)
    raw_bytes = await read_upload_limited(file)

    with secure_temp_file(ext, raw_bytes) as temp_path:
        try:
            artifacts = process_voice_file(temp_path)
        except AudioProcessingError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

    bundle = model_manager.get("voice_raw")
    if bundle is not None:
        prediction = bundle.predict(
            modality="voice",
            workflow_type="raw_audio",
            features=artifacts.features,
            quality_score=artifacts.quality_score,
            quality_status=artifacts.quality_status,
            warnings=artifacts.warnings,
        )
    else:
        warnings = list(artifacts.warnings) + [
            "No trained raw-audio voice model artifact is currently loaded; acoustic features extracted without ML score."
        ]
        prediction = ModalityPredictionBlock(
            modality="voice",
            available=True,
            workflow_type="raw_audio",
            model_used=None,
            model_version=None,
            model_status="feature_extraction_only",
            raw_score=None,
            calibrated_probability=None,
            is_calibrated=False,
            classification_label=None,
            quality_score=round(artifacts.quality_score, 2),
            quality_status=artifacts.quality_status,  # type: ignore[arg-type]
            warnings=warnings,
            shap_explanations=[],
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    assessment = save_voice_assessment(
        db=db,
        subject_code=clean_subject,
        workflow_type="raw_audio",
        duration_sec=artifacts.duration_sec,
        sample_rate_hz=artifacts.sample_rate,
        silence_ratio=artifacts.silence_ratio,
        snr_db=artifacts.snr_db,
        features=artifacts.features,
        prediction=prediction,
        processing_ms=elapsed_ms,
        notes=notes,
    )
    _log_assessment_monitoring(db, "voice_raw", assessment.id, artifacts.features, prediction)

    return VoiceAnalyzeResponse(
        assessment_id=assessment.id,
        subject_code=clean_subject,
        created_at=assessment.created_at,
        workflow_type="raw_audio",
        audio_duration_sec=round(artifacts.duration_sec, 3),
        sample_rate_hz=artifacts.sample_rate,
        silence_ratio=round(artifacts.silence_ratio, 4),
        snr_db=round(artifacts.snr_db, 2),
        extracted_features={k: round(v, 5) for k, v in artifacts.features.items()},
        prediction=prediction,
        processing_ms=elapsed_ms,
        raw_recording_retained=settings.RETAIN_RAW_RECORDINGS,
        disclaimer=MEDICAL_DISCLAIMER,
    )


@router.post("/voice/analyze-tabular", response_model=VoiceAnalyzeResponse, tags=["Module A: Voice"])
def analyze_voice_tabular(
    payload: VoiceTabularRequest,
    db: Session = Depends(get_db),
) -> VoiceAnalyzeResponse:
    """
    Workflow A: Classify pre-extracted UCI Parkinson's tabular acoustic features (distinct from raw audio).
    """
    t0 = time.perf_counter()
    clean_subject = sanitize_subject_code(payload.subject_code)
    bundle_470 = model_manager.get("voice_uci_470")
    bundle_174 = model_manager.get("voice_uci")

    matched_470 = sum(1 for f in bundle_470.feature_names if f in payload.features) if bundle_470 else 0
    matched_174 = sum(1 for f in bundle_174.feature_names if f in payload.features) if bundle_174 else 0

    if bundle_470 is not None and matched_470 >= max(100, len(bundle_470.feature_names) // 2):
        bundle = bundle_470
        matched = matched_470
        default_wf = "voice_uci_470"
    elif bundle_174 is not None:
        bundle = bundle_174
        matched = matched_174
        default_wf = "voice_uci"
    else:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="UCI tabular voice model artifact is not trained or loaded.",
        )

    if not payload.features:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Feature dictionary cannot be empty.",
        )

    if matched < max(3, len(bundle.feature_names) // 2):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Insufficient UCI voice features provided ({matched}/{len(bundle.feature_names)} matched).",
        )

    q_score = round((matched / len(bundle.feature_names)) * 100.0, 2)
    q_status = "good" if q_score >= 85 else ("fair" if q_score >= 60 else "poor")
    prediction = bundle.predict(
        modality="voice",
        workflow_type="tabular_uci",
        features=payload.features,
        quality_score=q_score,
        quality_status=q_status,
        warnings=["Workflow A uses pre-extracted UCI tabular acoustic descriptors, not raw waveform audio."],
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    assessment = save_voice_assessment(
        db=db,
        subject_code=clean_subject,
        workflow_type="tabular_uci",
        duration_sec=None,
        sample_rate_hz=None,
        silence_ratio=None,
        snr_db=None,
        features=payload.features,
        prediction=prediction,
        processing_ms=elapsed_ms,
        notes=payload.notes,
    )
    _log_assessment_monitoring(db, default_wf, assessment.id, payload.features, prediction)

    return VoiceAnalyzeResponse(
        assessment_id=assessment.id,
        subject_code=clean_subject,
        created_at=assessment.created_at,
        workflow_type="tabular_uci",
        extracted_features=payload.features,
        prediction=prediction,
        processing_ms=elapsed_ms,
        raw_recording_retained=False,
        disclaimer=MEDICAL_DISCLAIMER,
    )


@router.post("/handwriting/analyze", response_model=HandwritingAnalyzeResponse, tags=["Module B: Handwriting"])
def analyze_handwriting(
    payload: HandwritingAnalyzeRequest,
    db: Session = Depends(get_db),
) -> HandwritingAnalyzeResponse:
    t0 = time.perf_counter()
    clean_subject = sanitize_subject_code(payload.subject_code)

    try:
        artifacts = process_handwriting_points(
            points=[pt.model_dump() for pt in payload.points],
            task_type=payload.task_type,
            canvas_width=payload.canvas_width,
            canvas_height=payload.canvas_height,
        )
    except HandwritingProcessingError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    bundle = model_manager.get("handwriting")
    if bundle is not None:
        warnings = list(artifacts.warnings) + [
            "Handwriting spiral regularity & tremor metrics alone cannot diagnose Parkinson's disease."
        ]
        prediction = bundle.predict(
            modality="handwriting",
            workflow_type=f"tablet_{payload.task_type}",
            features=artifacts.features,
            quality_score=artifacts.quality_score,
            quality_status=artifacts.quality_status,
            warnings=warnings,
        )
    else:
        warnings = list(artifacts.warnings) + [
            "No trained handwriting model artifact loaded; kinematic & OpenCV geometric features extracted only."
        ]
        prediction = ModalityPredictionBlock(
            modality="handwriting",
            available=True,
            workflow_type=f"tablet_{payload.task_type}",
            model_used=None,
            model_version=None,
            model_status="feature_extraction_only",
            raw_score=None,
            calibrated_probability=None,
            is_calibrated=False,
            classification_label=None,
            quality_score=round(artifacts.quality_score, 2),
            quality_status=artifacts.quality_status,  # type: ignore[arg-type]
            warnings=warnings,
            shap_explanations=[],
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    assessment = save_handwriting_assessment(
        db=db,
        subject_code=clean_subject,
        task_type=payload.task_type,
        stroke_count=artifacts.stroke_count,
        point_count=artifacts.point_count,
        duration_sec=artifacts.duration_sec,
        features=artifacts.features,
        processed_preview_b64=artifacts.processed_preview_b64,
        prediction=prediction,
        processing_ms=elapsed_ms,
        notes=payload.notes,
    )
    _log_assessment_monitoring(db, "handwriting", assessment.id, artifacts.features, prediction)

    return HandwritingAnalyzeResponse(
        assessment_id=assessment.id,
        subject_code=clean_subject,
        created_at=assessment.created_at,
        task_type=payload.task_type,
        stroke_count=artifacts.stroke_count,
        point_count=artifacts.point_count,
        duration_sec=round(artifacts.duration_sec, 3),
        extracted_features={k: round(v, 5) for k, v in artifacts.features.items()},
        processed_preview_b64=artifacts.processed_preview_b64,
        spectrum_summary=artifacts.spectrum_summary,
        prediction=prediction,
        processing_ms=elapsed_ms,
        disclaimer=MEDICAL_DISCLAIMER,
    )


@router.post("/gait/analyze", response_model=GaitAnalyzeResponse, tags=["Module C: Gait"])
async def analyze_gait_video(
    file: UploadFile = File(...),
    subject_code: str = Form("PARTICIPANT-001"),
    notes: str | None = Form(None),
    db: Session = Depends(get_db),
) -> GaitAnalyzeResponse:
    """Analyze walking video using OpenCV + MediaPipe PoseLandmarker."""
    t0 = time.perf_counter()
    clean_subject = sanitize_subject_code(subject_code)
    ext = validate_upload_filename(file.filename, VIDEO_EXTENSIONS)
    raw_bytes = await read_upload_limited(file)

    with secure_temp_file(ext, raw_bytes) as temp_path:
        try:
            artifacts = process_gait_video(temp_path)
        except GaitProcessingError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

    calibration_note = (
        "Uncalibrated monocular 2D video: angular kinematics, symmetry ratios, and FFT step cadence "
        "are computed in image-normalized space. Absolute stride length (m) and speed (m/s) are intentionally withheld."
    )

    bundle = model_manager.get("gait_pose")
    if bundle is not None:
        prediction = bundle.predict(
            modality="gait",
            workflow_type="video_pose",
            features=artifacts.features,
            quality_score=artifacts.quality_score,
            quality_status=artifacts.quality_status,
            warnings=artifacts.warnings,
        )
    else:
        warnings = list(artifacts.warnings) + [
            "Video pose biomechanics extracted via MediaPipe PoseLandmarker. No supervised 2D video-pose PD classifier "
            "is loaded (the trained gait classifier uses PhysioNet VGRF pressure sensors, not uncalibrated 2D video)."
        ]
        prediction = ModalityPredictionBlock(
            modality="gait",
            available=True,
            workflow_type="video_pose",
            model_used=None,
            model_version=None,
            model_status="feature_extraction_only",
            raw_score=None,
            calibrated_probability=None,
            is_calibrated=False,
            classification_label=None,
            quality_score=round(artifacts.quality_score, 2),
            quality_status=artifacts.quality_status,  # type: ignore[arg-type]
            warnings=warnings,
            shap_explanations=[],
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    assessment = save_gait_assessment(
        db=db,
        subject_code=clean_subject,
        source_type="video_pose",
        duration_sec=artifacts.duration_sec,
        fps=artifacts.fps,
        frames_processed=artifacts.frames_processed,
        pose_detection_rate=artifacts.pose_detection_rate,
        features=artifacts.features,
        timeline=artifacts.timeline,
        prediction=prediction,
        processing_ms=elapsed_ms,
        notes=notes,
    )
    _log_assessment_monitoring(db, "gait_pose", assessment.id, artifacts.features, prediction)

    return GaitAnalyzeResponse(
        assessment_id=assessment.id,
        subject_code=clean_subject,
        created_at=assessment.created_at,
        source_type="video_pose",
        duration_sec=round(artifacts.duration_sec, 3),
        fps=round(artifacts.fps, 2),
        frames_processed=artifacts.frames_processed,
        pose_detection_rate=round(artifacts.pose_detection_rate, 4),
        extracted_features={k: round(v, 5) for k, v in artifacts.features.items()},
        timeline=artifacts.timeline,  # type: ignore[arg-type]
        skeleton_preview_b64=artifacts.skeleton_preview_b64,
        calibration_note=calibration_note,
        prediction=prediction,
        processing_ms=elapsed_ms,
        raw_recording_retained=settings.RETAIN_RAW_RECORDINGS,
        disclaimer=MEDICAL_DISCLAIMER,
    )


def _db_row_to_prediction_block(modality: str, row: Any) -> ModalityPredictionBlock:
    try:
        warnings = json.loads(row.warnings_json) if row.warnings_json else []
    except Exception:
        warnings = []
    try:
        shap_raw = json.loads(row.shap_explanation_json) if row.shap_explanation_json else []
    except Exception:
        shap_raw = []

    workflow = getattr(row, "workflow_type", None) or getattr(row, "task_type", None) or getattr(row, "source_type", "unknown")
    return ModalityPredictionBlock(
        modality=modality,  # type: ignore[arg-type]
        available=True,
        workflow_type=str(workflow),
        model_used=row.model_name,
        model_version=row.model_version,
        model_status="trained_and_loaded" if row.model_name else "feature_extraction_only",
        raw_score=row.raw_score,
        calibrated_probability=row.calibrated_probability,
        is_calibrated=row.is_calibrated,
        classification_label=row.classification_label,
        quality_score=row.quality_score,
        quality_status=row.quality_status,
        warnings=warnings,
        shap_explanations=shap_raw,
    )


@router.post("/fusion/analyze", response_model=FusionAnalyzeResponse, tags=["Multimodal Fusion"])
def analyze_fusion(
    payload: FusionAnalyzeRequest,
    db: Session = Depends(get_db),
) -> FusionAnalyzeResponse:
    clean_subject = sanitize_subject_code(payload.subject_code)
    if not any([payload.voice_assessment_id, payload.handwriting_assessment_id, payload.gait_assessment_id]):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Provide at least one assessment ID (voice, handwriting, or gait) for multimodal review.",
        )

    independent_outputs: dict[str, ModalityPredictionBlock] = {}
    voice_rec: VoiceResult | None = None
    hw_rec: HandwritingResult | None = None
    gait_rec: GaitResult | None = None

    if payload.voice_assessment_id:
        voice_rec = db.query(VoiceResult).filter(VoiceResult.assessment_id == payload.voice_assessment_id).first()
        if voice_rec is None:
            raise HTTPException(status_code=404, detail="Referenced voice_assessment_id not found.")
        independent_outputs["voice"] = _db_row_to_prediction_block("voice", voice_rec)

    if payload.handwriting_assessment_id:
        hw_rec = db.query(HandwritingResult).filter(HandwritingResult.assessment_id == payload.handwriting_assessment_id).first()
        if hw_rec is None:
            raise HTTPException(status_code=404, detail="Referenced handwriting_assessment_id not found.")
        independent_outputs["handwriting"] = _db_row_to_prediction_block("handwriting", hw_rec)

    if payload.gait_assessment_id:
        gait_rec = db.query(GaitResult).filter(GaitResult.assessment_id == payload.gait_assessment_id).first()
        if gait_rec is None:
            raise HTTPException(status_code=404, detail="Referenced gait_assessment_id not found.")
        independent_outputs["gait"] = _db_row_to_prediction_block("gait", gait_rec)

    fusion_out = fusion_engine.evaluate(independent_outputs)
    assessment = save_multimodal_fusion_assessment(
        db=db,
        subject_code=clean_subject,
        voice_rec=voice_rec,
        handwriting_rec=hw_rec,
        gait_rec=gait_rec,
        fusion_output=fusion_out,
        notes=payload.notes,
    )

    return FusionAnalyzeResponse(
        assessment_id=assessment.id,
        subject_code=clean_subject,
        created_at=assessment.created_at,
        fusion_status=fusion_out["fusion_status"],
        fusion_strategy=fusion_out["fusion_strategy"],
        unavailable_reason=fusion_out.get("unavailable_reason"),
        missing_data_explanation=fusion_out.get("missing_data_explanation"),
        modalities_evaluated=fusion_out["modalities_evaluated"],
        independent_outputs=independent_outputs,
        modality_weights=fusion_out.get("modality_weights", {}),
        combined_score=fusion_out.get("combined_score"),
        calibrated_probability=fusion_out.get("calibrated_probability"),
        is_calibrated=bool(fusion_out.get("is_calibrated", False)),
        classification_label=fusion_out.get("classification_label"),
        reliability_index=fusion_out.get("reliability_index"),
        disclaimer=MEDICAL_DISCLAIMER,
    )


@router.get("/assessments", tags=["Assessments & History"])
def list_assessments(
    subject_code: str | None = Query(default=None),
    assessment_type: str | None = Query(default=None),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    q = (
        db.query(Assessment)
        .options(
            joinedload(Assessment.user),
            joinedload(Assessment.voice_result),
            joinedload(Assessment.handwriting_result),
            joinedload(Assessment.gait_result),
            joinedload(Assessment.fusion_result),
        )
        .join(User, Assessment.user_id == User.id)
    )
    if subject_code:
        q = q.filter(User.subject_code == sanitize_subject_code(subject_code))
    if assessment_type:
        q = q.filter(Assessment.assessment_type == assessment_type)
    if date_from:
        try:
            dt_from = datetime.fromisoformat(date_from)
            q = q.filter(Assessment.created_at >= dt_from)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="Invalid date_from ISO format.") from exc
    if date_to:
        try:
            dt_to = datetime.fromisoformat(date_to)
            q = q.filter(Assessment.created_at <= dt_to)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="Invalid date_to ISO format.") from exc

    total = q.count()
    rows = q.order_by(desc(Assessment.created_at)).offset(offset).limit(limit).all()
    items = [assessment_to_summary(r).model_dump() for r in rows]
    return {"total": total, "items": items}


@router.get("/assessments/{assessment_id}", response_model=AssessmentDetailResponse, tags=["Assessments & History"])
def get_assessment(assessment_id: str, db: Session = Depends(get_db)) -> AssessmentDetailResponse:
    detail = get_assessment_detail(db, assessment_id)
    if detail is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Assessment not found.")
    return detail


@router.delete("/assessments/{assessment_id}", tags=["Assessments & History"])
def delete_assessment(assessment_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    a = db.query(Assessment).filter(Assessment.id == assessment_id).first()
    if a is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Assessment not found.")
    db.delete(a)
    db.commit()
    return {"deleted": True, "assessment_id": assessment_id}


@router.get("/assessments/{assessment_id}/report", tags=["PDF & Exports"])
def download_assessment_pdf(assessment_id: str, db: Session = Depends(get_db)) -> Response:
    detail = get_assessment_detail(db, assessment_id)
    if detail is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Assessment not found.")
    pdf_bytes = generate_assessment_pdf(detail.model_dump())
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="neurotrace-x-report-{assessment_id[:8]}.pdf"'
        },
    )


@router.get("/assessments/{assessment_id}/export", tags=["PDF & Exports"])
def export_assessment_json(assessment_id: str, db: Session = Depends(get_db)) -> Response:
    detail = get_assessment_detail(db, assessment_id)
    if detail is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Assessment not found.")
    payload = detail.model_dump(mode="json")
    return Response(
        content=json.dumps(payload, indent=2),
        media_type="application/json",
        headers={
            "Content-Disposition": f'attachment; filename="neurotrace-x-export-{assessment_id[:8]}.json"'
        },
    )


@router.get("/dashboard/summary", response_model=DashboardSummaryResponse, tags=["Dashboard"])
def get_dashboard_summary(
    subject_code: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> DashboardSummaryResponse:
    clean_subj = sanitize_subject_code(subject_code) if subject_code else None
    q = (
        db.query(Assessment)
        .options(
            joinedload(Assessment.user),
            joinedload(Assessment.voice_result),
            joinedload(Assessment.handwriting_result),
            joinedload(Assessment.gait_result),
            joinedload(Assessment.fusion_result),
        )
        .join(User, Assessment.user_id == User.id)
    )
    if clean_subj:
        q = q.filter(User.subject_code == clean_subj)

    all_rows = q.order_by(desc(Assessment.created_at)).all()
    by_type: dict[str, int] = {"voice": 0, "handwriting": 0, "gait": 0, "multimodal": 0}
    q_scores: list[float] = []
    for r in all_rows:
        by_type[r.assessment_type] = by_type.get(r.assessment_type, 0) + 1
        if r.overall_quality_score is not None:
            q_scores.append(r.overall_quality_score)

    avg_q = round(sum(q_scores) / len(q_scores), 2) if q_scores else None
    recent = [assessment_to_summary(r) for r in all_rows[:8]]
    loaded = model_manager.status_summary()
    lifecycle = get_lifecycle_overview(db)
    model_alerts = [
        {
            "workflow_name": wf,
            "status": info["status"],
            "alert_message": info["alert_message"],
        }
        for wf, info in lifecycle["workflow_health"].items()
        if info["status"] in ("drift_warning", "degradation_flagged") and info.get("alert_message")
    ]

    return DashboardSummaryResponse(
        total_assessments=len(all_rows),
        assessments_by_type=by_type,
        average_quality_score=avg_q,
        active_models_count=sum(1 for v in loaded.values() if v),
        modalities_ready={
            "voice": loaded["voice_raw"] or loaded["voice_uci"],
            "handwriting": loaded["handwriting"],
            "gait": loaded["gait_vgrf"] or loaded["gait_pose"],
        },
        fusion_ready=fusion_engine.is_available,
        fusion_readiness_note=(
            "Validated participant-matched multimodal fusion active."
            if fusion_engine.is_available
            else "Fusion withheld: public voice, handwriting, and gait cohorts are non-matched across participants; modalities are evaluated independently."
        ),
        recent_assessments=recent,
        longitudinal_series=get_longitudinal_series(db, clean_subj, limit=40),
        baseline_summary=get_baseline_summary(db, clean_subj),
        model_alerts=model_alerts,
        disclaimer=MEDICAL_DISCLAIMER,
    )


@router.get("/history/trends", tags=["Assessments & History"])
def get_history_trends(
    subject_code: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    clean_subj = sanitize_subject_code(subject_code) if subject_code else None
    return {
        "series": get_longitudinal_series(db, clean_subj, limit=100),
        "baseline_summary": get_baseline_summary(db, clean_subj),
        "note": (
            "Measured biomarker trends reflect physical signal variation between sessions; "
            "model score fluctuations do not establish clinical disease progression."
        ),
    }


@router.get("/consent/{subject_code}", response_model=ConsentResponse | None, tags=["Privacy & DPDP"])
def get_latest_consent(subject_code: str, db: Session = Depends(get_db)) -> ConsentResponse | None:
    clean = sanitize_subject_code(subject_code)
    user = db.query(User).filter(User.subject_code == clean).first()
    if user is None:
        return None
    rec = (
        db.query(ConsentRecord)
        .filter(ConsentRecord.user_id == user.id)
        .order_by(desc(ConsentRecord.consented_at))
        .first()
    )
    if rec is None:
        return None
    return ConsentResponse(
        id=rec.id,
        subject_code=clean,
        consent_version=rec.consent_version,
        accepted=rec.accepted,
        retain_raw_recordings=rec.retain_raw_recordings,
        dpdp_notice_acknowledged=rec.dpdp_notice_acknowledged,
        consented_at=rec.consented_at,
        revoked_at=rec.revoked_at,
    )


@router.post("/consent", response_model=ConsentResponse, tags=["Privacy & DPDP"])
def record_consent(payload: ConsentRequest, db: Session = Depends(get_db)) -> ConsentResponse:
    clean = sanitize_subject_code(payload.subject_code)
    user = get_or_create_user(db, clean)
    user.display_name = payload.display_name
    user.age_band = payload.age_band

    rec = ConsentRecord(
        user_id=user.id,
        accepted=payload.accepted,
        retain_raw_recordings=payload.retain_raw_recordings,
        dpdp_notice_acknowledged=payload.dpdp_notice_acknowledged,
        revoked_at=None if payload.accepted else datetime.now(timezone.utc),
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return ConsentResponse(
        id=rec.id,
        subject_code=clean,
        consent_version=rec.consent_version,
        accepted=rec.accepted,
        retain_raw_recordings=rec.retain_raw_recordings,
        dpdp_notice_acknowledged=rec.dpdp_notice_acknowledged,
        consented_at=rec.consented_at,
        revoked_at=rec.revoked_at,
    )


@router.delete("/users/{subject_code}/data", tags=["Privacy & DPDP"])
def erase_participant_data(subject_code: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    """DPDP Right to Erasure: permanently delete all records for a participant subject_code."""
    clean = sanitize_subject_code(subject_code)
    user = db.query(User).filter(User.subject_code == clean).first()
    if user is None:
        return {"erased": False, "subject_code": clean, "message": "No stored records found for participant."}
    db.delete(user)
    db.commit()
    return {"erased": True, "subject_code": clean, "message": "All participant records erased permanently."}


@router.get("/admin/models/lifecycle", tags=["Admin Model Lifecycle"])
def get_admin_models_lifecycle(db: Session = Depends(get_db)) -> dict[str, Any]:
    """Return versioned registry, active pointers, drift/quality telemetry, and governance audit trail."""
    return get_lifecycle_overview(db)


@router.post("/admin/models/retrain", tags=["Admin Model Lifecycle"])
async def post_controlled_model_retrain(
    file: UploadFile = File(...),
    workflow_name: str = Form(...),
    new_version: str = Form(...),
    dataset_version: str = Form(...),
    dataset_source: str = Form(...),
    consent_verified: bool = Form(False),
    ground_truth_verified: bool = Form(False),
    initiated_by: str = Form("neuro-admin"),
    notes: str = Form(""),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """
    Controlled manual retraining on consented, ground-truth-labelled cohort data.
    Evaluates candidate against active model on independent held-out test set.
    Never promotes automatically without gate passage AND explicit human approval.
    """
    allowed_workflows = {"voice_uci", "voice_uci_470", "voice_raw", "handwriting", "gait_vgrf"}
    if workflow_name not in allowed_workflows:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Unsupported retraining workflow '{workflow_name}'. Choose one of {sorted(allowed_workflows)}.",
        )
    validate_upload_filename(file.filename, {".csv"})
    raw_bytes = await read_upload_limited(file)
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Could not parse retraining CSV: {exc}",
        ) from exc

    res = trigger_controlled_retraining(
        db=db,
        workflow_name=workflow_name,
        df=df,
        new_version=new_version.strip(),
        dataset_version=dataset_version.strip(),
        dataset_source=dataset_source.strip(),
        consent_verified=bool(consent_verified),
        ground_truth_verified=bool(ground_truth_verified),
        initiated_by=initiated_by.strip() or "neuro-admin",
        notes=notes.strip(),
    )
    out = {k: v for k, v in res.items() if k != "feature_baselines"}
    out["feature_baselines_count"] = len(res.get("feature_baselines", {}))
    return out


@router.post("/admin/models/{workflow_name}/approve/{version}", tags=["Admin Model Lifecycle"])
def post_approve_model_version(
    workflow_name: str,
    version: str,
    payload: LifecycleApproveRequest | None = Body(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    actor = (payload.actor if payload else "neuro-admin").strip() or "neuro-admin"
    return approve_and_promote_version(
        db=db,
        workflow_name=workflow_name,
        target_version=version,
        approved_by=actor,
    )


@router.post("/admin/models/{workflow_name}/rollback/{version}", tags=["Admin Model Lifecycle"])
def post_rollback_model_version(
    workflow_name: str,
    version: str,
    payload: LifecycleRollbackRequest | None = Body(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    actor = (payload.actor if payload else "neuro-admin").strip() or "neuro-admin"
    reason = (payload.reason if payload else "").strip()
    return rollback_to_version(
        db=db,
        workflow_name=workflow_name,
        target_version=version,
        actor=actor,
        reason=reason,
    )
