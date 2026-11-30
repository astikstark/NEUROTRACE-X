"""Tests for Multimodal Fusion Engine, Cohort-Matching Policy, and Stacking Pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from app.schemas.assessments import ModalityPredictionBlock
from app.services.fusion_service import FusionEngine
from ml.training.train_fusion import train_validated_fusion_stack


def _sample_pred_block(modality: str, score: float | None, quality: float) -> ModalityPredictionBlock:
    return ModalityPredictionBlock(
        modality=modality,  # type: ignore[arg-type]
        available=True,
        workflow_type="test",
        model_used="RandomForest" if score is not None else None,
        model_version="v1" if score is not None else None,
        model_status="trained_and_loaded" if score is not None else "feature_extraction_only",
        raw_score=score,
        calibrated_probability=None,
        is_calibrated=False,
        classification_label="elevated_parkinsonian_pattern" if (score or 0) >= 0.5 else None,
        quality_score=quality,
        quality_status="good",
        warnings=[],
        shap_explanations=[],
    )


def test_runtime_fusion_withholds_unmatched_predictions(tmp_path) -> None:
    """When no validated participant-matched fusion model exists, fusion MUST return unavailable."""
    engine = FusionEngine(artifacts_dir=tmp_path)
    assert engine.is_available is False

    out = engine.evaluate(
        {
            "voice": _sample_pred_block("voice", 0.72, 88.0),
            "handwriting": _sample_pred_block("handwriting", 0.61, 90.0),
        }
    )
    assert out["fusion_status"] == "unavailable"
    assert out["combined_score"] is None
    assert out["calibrated_probability"] is None
    assert "unavailable" in out["unavailable_reason"].lower() or "matched" in out["unavailable_reason"].lower()


def test_fusion_stacking_pipeline_on_matched_test_fixture() -> None:
    """
    Verify out-of-fold late-fusion stacking, reliability weighting, and missing-modality masking
    on a clearly labelled synthetic participant-matched test fixture.
    """
    rng = np.random.default_rng(7)
    n = 60
    y = np.array([0] * 30 + [1] * 30)
    groups = np.array([f"SUBJ_{i}" for i in range(n)])

    oof_probs = {
        "voice": np.clip(0.25 + 0.5 * y + rng.normal(0, 0.12, n), 0.01, 0.99),
        "handwriting": np.clip(0.30 + 0.45 * y + rng.normal(0, 0.14, n), 0.01, 0.99),
        "gait": np.clip(0.35 + 0.35 * y + rng.normal(0, 0.16, n), 0.01, 0.99),
    }
    quality = {
        "voice": np.full(n, 85.0),
        "handwriting": np.full(n, 90.0),
        "gait": np.full(n, 75.0),
    }
    avail = {
        "voice": np.ones(n),
        "handwriting": np.ones(n),
        "gait": (rng.random(n) > 0.2).astype(float),  # 20% missing gait modality
    }

    # Must reject unless explicitly verified matched
    with pytest.raises(ValueError):
        train_validated_fusion_stack(oof_probs, quality, avail, y, groups, participant_matched_verified=False)

    res = train_validated_fusion_stack(oof_probs, quality, avail, y, groups, participant_matched_verified=True)
    assert res["participant_matched_verified"] is True
    assert res["best_meta_model"] is not None
    assert len(res["meta_comparison"]) == 3
    best_auc = res["meta_comparison"][res["best_meta_model_name"]]["roc_auc"]
    assert best_auc is not None and best_auc > 0.80
