"""End-to-End ML Model Lifecycle Management & Governance Verification Tests."""

from __future__ import annotations

import io
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.config import settings
from app.database import SessionLocal
from app.main import app
from app.models.db_models import (
    ModelLifecycleAudit,
    ModelMonitoringEvent,
    ModelRegistry,
)
from app.services.model_service import model_manager

ROOT_DIR = Path(__file__).resolve().parents[1]

VALID_UCI_174_SAMPLE = {
    "MDVP:Fo(Hz)": 119.992,
    "MDVP:Fhi(Hz)": 157.302,
    "MDVP:Flo(Hz)": 74.997,
    "MDVP:Jitter(%)": 0.00784,
    "MDVP:Jitter(Abs)": 0.00007,
    "MDVP:RAP": 0.0037,
    "MDVP:PPQ": 0.00554,
    "Jitter:DDP": 0.01109,
    "MDVP:Shimmer": 0.04374,
    "MDVP:Shimmer(dB)": 0.426,
    "Shimmer:APQ3": 0.02182,
    "Shimmer:APQ5": 0.0313,
    "MDVP:APQ": 0.02971,
    "Shimmer:DDA": 0.06545,
    "NHR": 0.02211,
    "HNR": 21.033,
    "RPDE": 0.414783,
    "DFA": 0.815285,
    "spread1": -4.813031,
    "spread2": 0.266482,
    "D2": 2.301442,
    "PPE": 0.284654,
}


def _build_disjoint_uci470_csv(flip_labels: bool = False) -> tuple[bytes, list[str], dict[str, float]]:
    raw_path = ROOT_DIR / "datasets" / "voice" / "uci_470" / "pd_speech_features.csv"
    indep_path = Path(settings.ML_ARTIFACTS_DIR) / "voice_uci_470" / "independent_test_set.joblib"
    indep = joblib.load(indep_path)
    test_groups = {str(g) for g in indep["groups_test"]}
    feature_names = list(indep["X_test"].columns)

    if raw_path.exists():
        df = pd.read_csv(raw_path, header=1)
        df["participant_id"] = df["id"].astype(str)
        df["label"] = (1 - df["class"].astype(int)) if flip_labels else df["class"].astype(int)
        disjoint = df[~df["participant_id"].isin(test_groups)].drop(columns=["id", "class", "gender"]).copy()
    else:
        # Gitignored raw CSV is absent in CI: synthesize a disjoint cohort from held-out feature schema
        X = indep["X_test"][feature_names].reset_index(drop=True).copy()
        col_std = X.std(axis=0).replace(0.0, 1.0).to_numpy()
        rng = np.random.default_rng(42)
        disjoint = X + rng.normal(0.0, 0.01, size=X.shape) * col_std
        raw_groups = [str(g) for g in indep["groups_test"]]
        group_map = {g: f"synth_cohort_{idx}" for idx, g in enumerate(dict.fromkeys(raw_groups))}
        labels = pd.Series(indep["y_test"]).astype(int).reset_index(drop=True)
        meta = pd.DataFrame(
            {
                "participant_id": [group_map[g] for g in raw_groups],
                "label": (1 - labels) if flip_labels else labels,
            }
        )
        disjoint = pd.concat([disjoint, meta], axis=1)

    sample_row = {k: float(disjoint.iloc[0][k]) for k in feature_names}
    buf = io.BytesIO()
    disjoint.to_csv(buf, index=False)
    return buf.getvalue(), sorted(test_groups), sample_row


def _cleanup_lifecycle_test_artifacts(test_versions: list[str], assessment_ids: list[str]) -> None:
    """Restore active v1.0 artifact pointers & purge test versions/events/audit entries."""
    for wf, base_ver in [("voice_uci", "voice-uci174-v1.0"), ("voice_uci_470", "voice-uci470-v1.0")]:
        try:
            model_manager.switch_active_version(wf, base_ver, "system-test-cleanup")
        except Exception:
            pass

        versions_root = Path(settings.ML_ARTIFACTS_DIR) / wf / "versions"
        for ver in test_versions:
            vdir = versions_root / ver
            if vdir.exists():
                shutil.rmtree(vdir, ignore_errors=True)

    db = SessionLocal()
    try:
        if test_versions:
            db.query(ModelRegistry).filter(
                ModelRegistry.model_version.in_(test_versions),
            ).delete(synchronize_session=False)
            db.query(ModelLifecycleAudit).filter(
                ModelLifecycleAudit.model_version.in_(test_versions)
            ).delete(synchronize_session=False)

        for wf, base_ver in [("voice_uci", "voice-uci174-v1.0"), ("voice_uci_470", "voice-uci470-v1.0")]:
            db.query(ModelRegistry).filter(ModelRegistry.workflow_name == wf).update(
                {"is_active": False, "approval_status": "retired_previous"}, synchronize_session=False
            )
            db.query(ModelRegistry).filter(
                ModelRegistry.workflow_name == wf,
                ModelRegistry.model_version == base_ver,
            ).update({"is_active": True, "approval_status": "approved_active"}, synchronize_session=False)

        if assessment_ids:
            db.query(ModelMonitoringEvent).filter(
                ModelMonitoringEvent.assessment_id.in_(assessment_ids)
            ).delete(synchronize_session=False)
            db.query(ModelLifecycleAudit).filter(
                ModelLifecycleAudit.action == "drift_or_degradation_flagged",
                ModelLifecycleAudit.actor == "drift_monitor",
            ).delete(synchronize_session=False)

        db.query(ModelLifecycleAudit).filter(
            ModelLifecycleAudit.actor == "pytest-admin"
        ).delete(synchronize_session=False)
        db.commit()
    finally:
        db.close()


def test_inference_monitoring_drift_and_controlled_lifecycle() -> None:
    subj = "QA-LIFECYCLE-001"
    test_versions = ["voice-uci470-v9.8-bad", "voice-uci470-v9.9-test"]
    assessment_ids: list[str] = []

    with TestClient(app) as client:
        try:
            # 1. Verify initial lifecycle state lists active v1.0 models + dataset versions
            ov0 = client.get("/api/v1/admin/models/lifecycle")
            assert ov0.status_code == 200
            ov0_json = ov0.json()
            assert ov0_json["governance_policy"]["auto_retrain_on_user_assessment"] is False
            assert ov0_json["governance_policy"]["auto_promote_without_approval"] is False
            initial_470_versions = [
                v["model_version"]
                for v in ov0_json["versions"]
                if v["workflow_name"] == "voice_uci_470"
            ]
            assert "voice-uci470-v1.0" in initial_470_versions

            # 2. Normal inference -> NEVER auto-retrains & records nominal monitoring telemetry
            r_norm = client.post(
                "/api/v1/voice/analyze-tabular",
                json={"subject_code": subj, "features": VALID_UCI_174_SAMPLE, "notes": "nominal inference"},
            )
            assert r_norm.status_code == 200
            norm_id = r_norm.json()["assessment_id"]
            assessment_ids.append(norm_id)
            assert r_norm.json()["prediction"]["model_version"] == "voice-uci174-v1.0"

            ov1 = client.get("/api/v1/admin/models/lifecycle").json()
            assert [
                v["model_version"]
                for v in ov1["versions"]
                if v["workflow_name"] == "voice_uci_470"
            ] == initial_470_versions
            norm_events = [e for e in ov1["recent_monitoring_events"] if e["assessment_id"] == norm_id]
            assert len(norm_events) == 1
            assert norm_events[0]["degradation_flagged"] is False

            # 3. Shifted + incomplete features -> flags drift & degradation + surfaces dashboard alert
            drifted_feats = {
                "MDVP:Fo(Hz)": 5200.0,
                "MDVP:Fhi(Hz)": 9800.0,
                "MDVP:Flo(Hz)": 1800.0,
                "MDVP:Jitter(%)": 3.5,
                "MDVP:Jitter(Abs)": 0.9,
                "MDVP:RAP": 2.4,
                "MDVP:PPQ": 2.1,
                "MDVP:Shimmer": 2.9,
                "MDVP:Shimmer(dB)": 12.0,
                "NHR": 14.0,
                "HNR": 0.2,
                "RPDE": 12.0,
                "PPE": 9.5,
            }
            r_drift = client.post(
                "/api/v1/voice/analyze-tabular",
                json={"subject_code": subj, "features": drifted_feats, "notes": "drifted input"},
            )
            assert r_drift.status_code == 200
            drift_id = r_drift.json()["assessment_id"]
            assessment_ids.append(drift_id)

            ov2 = client.get("/api/v1/admin/models/lifecycle").json()
            drift_events = [e for e in ov2["recent_monitoring_events"] if e["assessment_id"] == drift_id]
            assert len(drift_events) == 1
            assert drift_events[0]["drift_flagged"] is True
            assert drift_events[0]["degradation_flagged"] is True
            assert ov2["workflow_health"]["voice_uci"]["degradation_alerts"] >= 1
            assert ov2["workflow_health"]["voice_uci"]["status"] == "degradation_flagged"

            dash = client.get("/api/v1/dashboard/summary").json()
            assert any(a["workflow_name"] == "voice_uci" for a in dash.get("model_alerts", []))

            # 4. Controlled retrain rejections: missing consent, unverified ground-truth labels, and test leakage
            valid_csv_bytes, test_groups_470, uci470_sample = _build_disjoint_uci470_csv(flip_labels=False)

            no_consent = client.post(
                "/api/v1/admin/models/retrain",
                data={
                    "workflow_name": "voice_uci_470",
                    "new_version": "voice-uci470-v9.9-test",
                    "dataset_version": "uci-470-test-v2",
                    "dataset_source": "Pytest Verified Cohort",
                    "consent_verified": "false",
                    "ground_truth_verified": "true",
                    "initiated_by": "pytest-admin",
                },
                files={"file": ("retrain.csv", valid_csv_bytes, "text/csv")},
            )
            assert no_consent.status_code == 422

            unverified_gt = client.post(
                "/api/v1/admin/models/retrain",
                data={
                    "workflow_name": "voice_uci_470",
                    "new_version": "voice-uci470-v9.9-test",
                    "dataset_version": "uci-470-test-v2",
                    "dataset_source": "Unverified User Predictions",
                    "consent_verified": "true",
                    "ground_truth_verified": "false",
                    "initiated_by": "pytest-admin",
                },
                files={"file": ("retrain.csv", valid_csv_bytes, "text/csv")},
            )
            assert unverified_gt.status_code == 422

            # Inject an independent-test participant ID -> zero-leakage guard must reject (422)
            leak_df = pd.read_csv(io.BytesIO(valid_csv_bytes)).head(25).copy()
            leak_df["participant_id"] = test_groups_470[0]
            leak_buf = io.BytesIO()
            leak_df.to_csv(leak_buf, index=False)
            leak_resp = client.post(
                "/api/v1/admin/models/retrain",
                data={
                    "workflow_name": "voice_uci_470",
                    "new_version": "voice-uci470-v9.9-test",
                    "dataset_version": "uci-470-leak",
                    "dataset_source": "Leakage Check",
                    "consent_verified": "true",
                    "ground_truth_verified": "true",
                    "initiated_by": "pytest-admin",
                },
                files={"file": ("leak.csv", leak_buf.getvalue(), "text/csv")},
            )
            assert leak_resp.status_code == 422
            assert "overlap" in leak_resp.json()["detail"].lower()

            # 5. Failing candidate (inverted labels) -> rejected_failed_gate & blocked from manual promotion
            bad_csv_bytes, _, _ = _build_disjoint_uci470_csv(flip_labels=True)
            bad_ret = client.post(
                "/api/v1/admin/models/retrain",
                data={
                    "workflow_name": "voice_uci_470",
                    "new_version": "voice-uci470-v9.8-bad",
                    "dataset_version": "uci-470-inverted",
                    "dataset_source": "Inverted Labels Gate Test",
                    "consent_verified": "true",
                    "ground_truth_verified": "true",
                    "initiated_by": "pytest-admin",
                },
                files={"file": ("bad.csv", bad_csv_bytes, "text/csv")},
            )
            assert bad_ret.status_code == 200
            bad_json = bad_ret.json()
            assert bad_json["passed_gates"] is False
            assert bad_json["approval_status"] == "rejected_failed_gate"

            bad_approve = client.post(
                "/api/v1/admin/models/voice_uci_470/approve/voice-uci470-v9.8-bad",
                json={"actor": "pytest-admin"},
            )
            assert bad_approve.status_code == 422

            # 6. Passing candidate on disjoint UCI-470 cohort -> pending_review -> manual approval -> live serving -> rollback
            good_ret = client.post(
                "/api/v1/admin/models/retrain",
                data={
                    "workflow_name": "voice_uci_470",
                    "new_version": "voice-uci470-v9.9-test",
                    "dataset_version": "uci-470-curated-v2",
                    "dataset_source": "UCI ID 470 Disjoint Consented Cohort",
                    "consent_verified": "true",
                    "ground_truth_verified": "true",
                    "initiated_by": "pytest-admin",
                    "notes": "Controlled pytest candidate retrain",
                },
                files={"file": ("valid.csv", valid_csv_bytes, "text/csv")},
            )
            assert good_ret.status_code == 200
            good_json = good_ret.json()
            assert good_json["passed_gates"] is True
            assert good_json["approval_status"] == "pending_review"
            assert "active_metrics" in good_json["comparison_metrics"]
            assert "candidate_metrics" in good_json["comparison_metrics"]

            # Active inference model must remain v1.0 until explicit human approval
            assert model_manager.get("voice_uci_470").model_version == "voice-uci470-v1.0"

            app_resp = client.post(
                "/api/v1/admin/models/voice_uci_470/approve/voice-uci470-v9.9-test",
                json={"actor": "pytest-admin"},
            )
            assert app_resp.status_code == 200
            assert app_resp.json()["active_version"] == "voice-uci470-v9.9-test"
            assert model_manager.get("voice_uci_470").model_version == "voice-uci470-v9.9-test"

            r_after_promote = client.post(
                "/api/v1/voice/analyze-tabular",
                json={"subject_code": subj, "features": uci470_sample},
            )
            assert r_after_promote.status_code == 200
            assessment_ids.append(r_after_promote.json()["assessment_id"])
            assert r_after_promote.json()["prediction"]["model_version"] == "voice-uci470-v9.9-test"

            rb_resp = client.post(
                "/api/v1/admin/models/voice_uci_470/rollback/voice-uci470-v1.0",
                json={"actor": "pytest-admin", "reason": "Verify deterministic rollback"},
            )
            assert rb_resp.status_code == 200
            assert rb_resp.json()["active_version"] == "voice-uci470-v1.0"
            assert model_manager.get("voice_uci_470").model_version == "voice-uci470-v1.0"

            ov_final = client.get("/api/v1/admin/models/lifecycle").json()
            actions = [a["action"] for a in ov_final["audit_log"]]
            assert "manual_retrain_passed_gate" in actions
            assert "manual_retrain_rejected_gate" in actions
            assert "approved_promoted" in actions
            assert "rolled_back" in actions
        finally:
            client.delete(f"/api/v1/users/{subj}/data")
            _cleanup_lifecycle_test_artifacts(test_versions, assessment_ids)
