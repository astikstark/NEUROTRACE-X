"""
ML Model Lifecycle Management Service:
- Versioned registry synchronization & immutable version history
- Live input quality & feature drift monitoring
- Model degradation alerting
- Controlled manual retraining with independent test evaluation gates
- Explicit human approval/promotion & instant version rollback
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import HTTPException, status
from sqlalchemy import desc
from sqlalchemy.orm import Session

from app.config import settings
from app.models.db_models import (
    ModelLifecycleAudit,
    ModelMonitoringEvent,
    ModelRegistry,
)
from app.services.model_service import model_manager
from ml.monitoring.drift_monitor import evaluate_inference_drift
from ml.training.retrain_controlled import ControlledRetrainError, execute_controlled_retrain


def _safe_json_loads(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default


def sync_all_versioned_artifacts_to_db(db: Session) -> None:
    """
    Scan `ml/artifacts/<workflow>/versions/*/metadata.json` and `active_pointer.json`
    and ensure every versioned artifact is cleanly reflected in `model_registry`.
    """
    artifacts_root = Path(settings.ML_ARTIFACTS_DIR)
    for workflow_key, subdir in model_manager.WORKFLOW_DIRS.items():
        art_dir = artifacts_root / subdir
        versions_dir = art_dir / "versions"
        if not versions_dir.exists():
            continue

        active_version: str | None = None
        ptr_file = art_dir / "active_pointer.json"
        if ptr_file.exists():
            ptr = _safe_json_loads(ptr_file.read_text(encoding="utf-8"), {})
            active_version = ptr.get("active_version")

        modality = "voice" if workflow_key.startswith("voice") else ("gait" if workflow_key.startswith("gait") else workflow_key)
        for ver_dir in sorted(versions_dir.iterdir()):
            meta_file = ver_dir / "metadata.json"
            bundle_file = ver_dir / "model_bundle.joblib"
            if not meta_file.exists() or not bundle_file.exists():
                continue

            meta = _safe_json_loads(meta_file.read_text(encoding="utf-8"), {})
            ver = str(meta.get("model_version") or ver_dir.name)
            is_act = (ver == active_version)

            row = (
                db.query(ModelRegistry)
                .filter(
                    ModelRegistry.workflow_name == workflow_key,
                    ModelRegistry.model_version == ver,
                )
                .first()
            )
            if row is None:
                row = ModelRegistry(
                    modality=modality,
                    workflow_name=workflow_key,
                    model_name=str(meta.get("model_name", "Unknown")),
                    model_version=ver,
                    dataset_source=str(meta.get("dataset_source", "")),
                    dataset_version=str(meta.get("dataset_version", "v1.0")),
                    artifact_path=str(bundle_file),
                    feature_schema_json=json.dumps(meta.get("feature_names", [])),
                    metrics_json=json.dumps(meta.get("metrics", {})),
                    calibration_metrics_json=json.dumps(meta.get("calibration_metrics") or {}),
                    is_calibrated=bool(meta.get("is_calibrated", False)),
                    is_active=is_act,
                    approval_status="approved_active" if is_act else str(meta.get("approval_status", "retired_previous")),
                    approved_by=meta.get("approved_by"),
                    parent_version=meta.get("parent_version"),
                    passed_gates=bool(meta.get("passed_gates", True)),
                    gate_summary_json=json.dumps(meta.get("gate_summary")) if meta.get("gate_summary") else None,
                    comparison_metrics_json=json.dumps(meta.get("comparison_metrics")) if meta.get("comparison_metrics") else None,
                    feature_baselines_json=json.dumps(meta.get("feature_baselines") or {}),
                    notes=meta.get("notes"),
                )
                db.add(row)
                db.flush()
                # Log initial registration audit if empty for this version
                db.add(
                    ModelLifecycleAudit(
                        workflow_name=workflow_key,
                        model_version=ver,
                        action="initial_train" if is_act else "version_discovered",
                        actor=str(meta.get("approved_by") or "system"),
                        dataset_version=row.dataset_version,
                        consent_verified=True,
                        ground_truth_verified=True,
                        details_json=json.dumps({"model_name": row.model_name}),
                    )
                )
            else:
                row.is_active = is_act
                if is_act:
                    row.approval_status = "approved_active"
                elif row.approval_status == "approved_active":
                    row.approval_status = "retired_previous"
                if not row.feature_baselines_json and meta.get("feature_baselines"):
                    row.feature_baselines_json = json.dumps(meta["feature_baselines"])
                if not row.dataset_version:
                    row.dataset_version = str(meta.get("dataset_version", "v1.0"))
    db.commit()


def record_inference_monitoring(
    db: Session,
    workflow_name: str,
    model_version: str,
    assessment_id: str | None,
    features: dict[str, float],
    feature_names: list[str],
    feature_baselines: dict[str, dict[str, float]] | None,
    quality_score: float,
    prediction_score: float | None,
) -> dict[str, Any]:
    """
    Evaluate input data quality & drift against training baselines on normal inference.
    NEVER retrains automatically; only logs telemetry and raises degradation flags.
    """
    res = evaluate_inference_drift(
        features=features,
        feature_names=feature_names,
        baselines=feature_baselines,
        quality_score=quality_score,
        prediction_score=prediction_score,
    )
    ev = ModelMonitoringEvent(
        workflow_name=workflow_name,
        model_version=model_version,
        assessment_id=assessment_id,
        input_quality_score=res["input_quality_score"],
        missing_feature_ratio=res["missing_feature_ratio"],
        drift_score=res["drift_score"],
        out_of_range_ratio=res["out_of_range_ratio"],
        prediction_score=res["prediction_score"],
        drift_flagged=res["drift_flagged"],
        degradation_flagged=res["degradation_flagged"],
        flag_reason=res["flag_reason"],
        top_drifted_features_json=json.dumps(res["top_drifted_features"]),
    )
    db.add(ev)
    if res["drift_flagged"] or res["degradation_flagged"]:
        db.add(
            ModelLifecycleAudit(
                workflow_name=workflow_name,
                model_version=model_version,
                action="drift_or_degradation_flagged",
                actor="drift_monitor",
                details_json=json.dumps(
                    {
                        "assessment_id": assessment_id,
                        "drift_score": res["drift_score"],
                        "out_of_range_ratio": res["out_of_range_ratio"],
                        "input_quality_score": res["input_quality_score"],
                        "flag_reason": res["flag_reason"],
                    }
                ),
            )
        )
    db.commit()
    return res


def get_lifecycle_overview(db: Session) -> dict[str, Any]:
    """Assemble full Administrator Model Lifecycle Dashboard payload."""
    versions_rows = (
        db.query(ModelRegistry)
        .order_by(ModelRegistry.workflow_name.asc(), ModelRegistry.trained_at.desc())
        .all()
    )
    monitoring_rows = (
        db.query(ModelMonitoringEvent)
        .order_by(desc(ModelMonitoringEvent.created_at))
        .limit(80)
        .all()
    )
    audit_rows = (
        db.query(ModelLifecycleAudit)
        .order_by(desc(ModelLifecycleAudit.created_at))
        .limit(50)
        .all()
    )

    # Group monitoring stats per workflow
    wf_events: dict[str, list[ModelMonitoringEvent]] = {}
    for m in monitoring_rows:
        wf_events.setdefault(m.workflow_name, []).append(m)

    workflow_health: dict[str, dict[str, Any]] = {}
    for wf in model_manager.WORKFLOW_DIRS:
        evs = wf_events.get(wf, [])[:20]
        if not evs:
            workflow_health[wf] = {
                "events_count": 0,
                "avg_quality_score": None,
                "avg_drift_score": 0.0,
                "drift_alerts": 0,
                "degradation_alerts": 0,
                "status": "no_inference_events_yet",
                "alert_message": None,
            }
        else:
            avg_q = round(sum(e.input_quality_score for e in evs) / len(evs), 2)
            avg_d = round(sum(e.drift_score for e in evs) / len(evs), 3)
            d_alerts = sum(1 for e in evs if e.drift_flagged)
            deg_alerts = sum(1 for e in evs if e.degradation_flagged)
            if deg_alerts >= 1 or avg_q < 55.0:
                status_str = "degradation_flagged"
                msg = (
                    f"Investigation recommended: {deg_alerts} degradation flag(s) across last {len(evs)} inferences "
                    f"(mean input quality {avg_q}/100, mean drift |z|={avg_d})."
                )
            elif d_alerts >= 2 or avg_d >= 2.5:
                status_str = "drift_warning"
                msg = f"Input feature drift detected in {d_alerts}/{len(evs)} recent inference(s) (mean |z|={avg_d})."
            else:
                status_str = "healthy"
                msg = None
            workflow_health[wf] = {
                "events_count": len(evs),
                "avg_quality_score": avg_q,
                "avg_drift_score": avg_d,
                "drift_alerts": d_alerts,
                "degradation_alerts": deg_alerts,
                "status": status_str,
                "alert_message": msg,
            }

    versions_list = []
    for r in versions_rows:
        versions_list.append(
            {
                "id": r.id,
                "modality": r.modality,
                "workflow_name": r.workflow_name,
                "model_name": r.model_name,
                "model_version": r.model_version,
                "dataset_source": r.dataset_source,
                "dataset_version": r.dataset_version,
                "is_calibrated": r.is_calibrated,
                "is_active": r.is_active,
                "approval_status": r.approval_status,
                "approved_by": r.approved_by,
                "approved_at": r.approved_at.isoformat() if r.approved_at else None,
                "parent_version": r.parent_version,
                "passed_gates": r.passed_gates,
                "gate_summary": _safe_json_loads(r.gate_summary_json, []),
                "comparison_metrics": _safe_json_loads(r.comparison_metrics_json, None),
                "metrics": _safe_json_loads(r.metrics_json, {}),
                "calibration_metrics": _safe_json_loads(r.calibration_metrics_json, {}),
                "feature_count": len(_safe_json_loads(r.feature_schema_json, [])),
                "trained_at": r.trained_at.isoformat(),
                "notes": r.notes,
            }
        )

    return {
        "active_workflows": model_manager.status_summary(),
        "workflow_health": workflow_health,
        "versions": versions_list,
        "recent_monitoring_events": [
            {
                "id": m.id,
                "workflow_name": m.workflow_name,
                "model_version": m.model_version,
                "assessment_id": m.assessment_id,
                "input_quality_score": m.input_quality_score,
                "missing_feature_ratio": m.missing_feature_ratio,
                "drift_score": m.drift_score,
                "out_of_range_ratio": m.out_of_range_ratio,
                "prediction_score": m.prediction_score,
                "drift_flagged": m.drift_flagged,
                "degradation_flagged": m.degradation_flagged,
                "flag_reason": m.flag_reason,
                "top_drifted_features": _safe_json_loads(m.top_drifted_features_json, []),
                "created_at": m.created_at.isoformat(),
            }
            for m in monitoring_rows[:30]
        ],
        "audit_log": [
            {
                "id": a.id,
                "workflow_name": a.workflow_name,
                "model_version": a.model_version,
                "action": a.action,
                "actor": a.actor,
                "dataset_version": a.dataset_version,
                "consent_verified": a.consent_verified,
                "ground_truth_verified": a.ground_truth_verified,
                "details": _safe_json_loads(a.details_json, {}),
                "created_at": a.created_at.isoformat(),
            }
            for a in audit_rows
        ],
        "governance_policy": {
            "auto_retrain_on_user_assessment": False,
            "auto_promote_without_approval": False,
            "requires_consent_and_ground_truth_labels": True,
            "unverified_predictions_as_labels_forbidden": True,
        },
    }


def trigger_controlled_retraining(
    db: Session,
    workflow_name: str,
    df: pd.DataFrame,
    new_version: str,
    dataset_version: str,
    dataset_source: str,
    consent_verified: bool,
    ground_truth_verified: bool,
    initiated_by: str,
    notes: str = "",
) -> dict[str, Any]:
    """Run controlled manual retraining, persist pending/rejected record, never auto-activate."""
    try:
        res = execute_controlled_retrain(
            workflow_key=workflow_name,
            new_df=df,
            new_version=new_version,
            dataset_version=dataset_version,
            dataset_source=dataset_source,
            consent_verified=consent_verified,
            ground_truth_verified=ground_truth_verified,
            initiated_by=initiated_by,
            artifacts_root=Path(settings.ML_ARTIFACTS_DIR),
            notes=notes,
        )
    except ControlledRetrainError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    modality = "voice" if workflow_name.startswith("voice") else ("gait" if workflow_name.startswith("gait") else workflow_name)
    reg = ModelRegistry(
        modality=modality,
        workflow_name=workflow_name,
        model_name=res["model_name"],
        model_version=res["model_version"],
        dataset_source=res["dataset_source"],
        dataset_version=res["dataset_version"],
        artifact_path=res["artifact_path"],
        feature_schema_json=json.dumps(res["feature_names"]),
        metrics_json=json.dumps(res["metrics"]),
        calibration_metrics_json=json.dumps(res["calibration_metrics"]),
        is_calibrated=res["is_calibrated"],
        is_active=False,  # STRICT: Never auto-activate without human approval
        approval_status=res["approval_status"],
        approved_by=None,
        parent_version=res["parent_version"],
        passed_gates=res["passed_gates"],
        gate_summary_json=json.dumps(res["gate_summary"]),
        comparison_metrics_json=json.dumps(res["comparison_metrics"]),
        feature_baselines_json=json.dumps(res["feature_baselines"]),
        notes=res["notes"],
    )
    db.add(reg)
    db.add(
        ModelLifecycleAudit(
            workflow_name=workflow_name,
            model_version=res["model_version"],
            action="manual_retrain_passed_gate" if res["passed_gates"] else "manual_retrain_rejected_gate",
            actor=initiated_by,
            dataset_version=dataset_version,
            consent_verified=consent_verified,
            ground_truth_verified=ground_truth_verified,
            details_json=json.dumps(
                {
                    "passed_gates": res["passed_gates"],
                    "candidate_metrics": res["metrics"],
                    "parent_version": res["parent_version"],
                }
            ),
        )
    )
    db.commit()
    return res


def approve_and_promote_version(
    db: Session, workflow_name: str, target_version: str, approved_by: str
) -> dict[str, Any]:
    """Promote a pending_review candidate version ONLY if it passed evaluation gates."""
    target = (
        db.query(ModelRegistry)
        .filter(
            ModelRegistry.workflow_name == workflow_name,
            ModelRegistry.model_version == target_version,
        )
        .first()
    )
    if target is None:
        raise HTTPException(status_code=404, detail=f"Model version '{target_version}' not found for '{workflow_name}'.")
    if not target.passed_gates or target.approval_status == "rejected_failed_gate":
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Cannot approve/promote a model version that failed independent evaluation gates.",
        )

    # Retire currently active versions for this workflow
    db.query(ModelRegistry).filter(
        ModelRegistry.workflow_name == workflow_name,
        ModelRegistry.is_active.is_(True),
    ).update({"is_active": False, "approval_status": "retired_previous"})

    target.is_active = True
    target.approval_status = "approved_active"
    target.approved_by = approved_by
    target.approved_at = datetime.now(timezone.utc)

    model_manager.switch_active_version(workflow_name, target_version, approved_by)

    db.add(
        ModelLifecycleAudit(
            workflow_name=workflow_name,
            model_version=target_version,
            action="approved_promoted",
            actor=approved_by,
            dataset_version=target.dataset_version,
            consent_verified=True,
            ground_truth_verified=True,
            details_json=json.dumps({"promoted_to_active": True}),
        )
    )
    db.commit()
    return {"promoted": True, "workflow_name": workflow_name, "active_version": target_version, "approved_by": approved_by}


def rollback_to_version(
    db: Session, workflow_name: str, target_version: str, actor: str, reason: str = ""
) -> dict[str, Any]:
    """Roll back an active workflow to a previously validated version."""
    target = (
        db.query(ModelRegistry)
        .filter(
            ModelRegistry.workflow_name == workflow_name,
            ModelRegistry.model_version == target_version,
        )
        .first()
    )
    if target is None:
        raise HTTPException(status_code=404, detail=f"Target rollback version '{target_version}' not found.")
    if not target.passed_gates or target.approval_status == "rejected_failed_gate":
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Cannot roll back to a version that failed evaluation gates.",
        )

    db.query(ModelRegistry).filter(
        ModelRegistry.workflow_name == workflow_name,
        ModelRegistry.is_active.is_(True),
    ).update({"is_active": False, "approval_status": "rolled_back"})

    target.is_active = True
    target.approval_status = "approved_active"
    target.approved_by = actor
    target.approved_at = datetime.now(timezone.utc)

    model_manager.switch_active_version(workflow_name, target_version, actor)

    db.add(
        ModelLifecycleAudit(
            workflow_name=workflow_name,
            model_version=target_version,
            action="rolled_back",
            actor=actor,
            dataset_version=target.dataset_version,
            consent_verified=True,
            ground_truth_verified=True,
            details_json=json.dumps({"reason": reason or "Administrator rollback"}),
        )
    )
    db.commit()
    return {"rolled_back": True, "workflow_name": workflow_name, "active_version": target_version, "actor": actor}
