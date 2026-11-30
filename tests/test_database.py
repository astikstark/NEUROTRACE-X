"""Database persistence, cascade deletion, baseline delta, and DPDP consent tests."""

from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.models.db_models import Assessment, AssessmentHistory, ConsentRecord, User, VoiceResult
from app.schemas.assessments import ModalityPredictionBlock
from app.services.assessment_service import (
    get_baseline_summary,
    get_longitudinal_series,
    save_voice_assessment,
)


def _memory_session():
    eng = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    from sqlalchemy import event

    @event.listens_for(eng, "connect")
    def _fk(dbapi_conn, _rec):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON;")
        cur.close()

    Base.metadata.create_all(bind=eng)
    return sessionmaker(bind=eng)()


def test_database_crud_baseline_and_cascade_delete() -> None:
    db = _memory_session()
    try:
        pred1 = ModalityPredictionBlock(
            modality="voice",
            available=True,
            workflow_type="raw_audio",
            model_used="RandomForest",
            model_version="v1",
            model_status="trained_and_loaded",
            raw_score=0.32,
            calibrated_probability=None,
            is_calibrated=False,
            classification_label="within_control_reference_range",
            quality_score=91.0,
            quality_status="good",
        )
        a1 = save_voice_assessment(
            db, "TEST_SUBJ_1", "raw_audio", 2.5, 16000, 0.1, 25.0,
            {"jitter_local_pct": 0.45}, pred1, 120.0
        )
        pred2 = pred1.model_copy(update={"raw_score": 0.65})
        a2 = save_voice_assessment(
            db, "TEST_SUBJ_1", "raw_audio", 2.4, 16000, 0.12, 24.0,
            {"jitter_local_pct": 0.85}, pred2, 110.0
        )

        series = get_longitudinal_series(db, "TEST_SUBJ_1")
        assert len(series) == 2
        assert series[0]["baseline_delta"] == 0.0
        assert series[1]["baseline_delta"] == 0.4  # 0.85 - 0.45

        summary = get_baseline_summary(db, "TEST_SUBJ_1")
        assert summary["voice"]["established"] is True
        assert summary["voice"]["sessions"] == 2

        # Cascade delete assessment 1
        db.delete(a1)
        db.commit()
        assert db.query(VoiceResult).filter(VoiceResult.assessment_id == a1.id).first() is None
        assert db.query(Assessment).count() == 1

        # Cascade delete user (DPDP erasure)
        user = db.query(User).filter(User.subject_code == "TEST_SUBJ_1").first()
        db.add(ConsentRecord(user_id=user.id, accepted=True, retain_raw_recordings=False))
        db.commit()
        db.delete(user)
        db.commit()
        assert db.query(Assessment).count() == 0
        assert db.query(AssessmentHistory).count() == 0
        assert db.query(ConsentRecord).count() == 0
    finally:
        db.close()
