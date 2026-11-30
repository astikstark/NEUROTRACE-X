"""
Multimodal Fusion Service (Section 5).

Enforces strict scientific integrity:
- Checks whether a validated participant-matched fusion model artifact exists.
- If a validated matched fusion model is loaded, runs reliability-aware late fusion
  with missing-modality masking.
- If NO participant-matched multimodal training dataset was available, NEVER
  fabricates a combined prediction: displays independent modality outputs, marks
  fusion_status='unavailable', and explains exactly what matched data is missing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from app.config import settings
from app.schemas.assessments import ModalityPredictionBlock


class FusionEngine:
    """Late-fusion and reliability-aware multimodal coordinator."""

    def __init__(self, artifacts_dir: Path | None = None) -> None:
        self.artifacts_dir = artifacts_dir or Path(settings.ML_ARTIFACTS_DIR)
        self.fusion_artifact: dict[str, Any] | None = None
        self.load_artifact()

    def load_artifact(self) -> None:
        """Load validated fusion artifact only if marked participant_matched=True."""
        fusion_path = self.artifacts_dir / "fusion" / "fusion_meta_model.joblib"
        if not fusion_path.exists():
            self.fusion_artifact = None
            return
        try:
            bundle = joblib.load(fusion_path)
            if isinstance(bundle, dict) and bundle.get("participant_matched_verified") is True:
                self.fusion_artifact = bundle
            else:
                self.fusion_artifact = None
        except Exception:
            self.fusion_artifact = None

    @property
    def is_available(self) -> bool:
        return self.fusion_artifact is not None

    def evaluate(
        self, independent_outputs: dict[str, ModalityPredictionBlock]
    ) -> dict[str, Any]:
        """
        Evaluate multimodal evidence from available modalities.
        Never fabricates a combined probability if matched training data is unavailable.
        """
        modalities_evaluated = list(independent_outputs.keys())

        if not self.is_available or self.fusion_artifact is None:
            missing_modalities = [m for m in ("voice", "handwriting", "gait") if m not in independent_outputs]
            return {
                "fusion_status": "unavailable",
                "fusion_strategy": "late_fusion_withheld_no_matched_cohort",
                "unavailable_reason": (
                    "Participant-matched multimodal training data is unavailable in the public open-access datasets "
                    "(voice, handwriting, and gait corpora originate from separate participant cohorts). "
                    "Per scientific validation policy, combined disease probability is NOT fabricated."
                ),
                "missing_data_explanation": (
                    "Training a calibrated late-fusion meta-classifier (Logistic Regression / Random Forest / XGBoost "
                    "with out-of-fold stacking and reliability weighting) requires synchronized, participant-matched "
                    "recordings across Voice, Handwriting, and Gait with shared participant IDs and clinical labels. "
                    + (
                        f"Additionally, this session did not include: {', '.join(missing_modalities)}."
                        if missing_modalities
                        else "All three modalities were evaluated independently below."
                    )
                ),
                "modalities_evaluated": modalities_evaluated,
                "modality_weights": {},
                "combined_score": None,
                "calibrated_probability": None,
                "is_calibrated": False,
                "classification_label": None,
                "reliability_index": None,
                "model_version": None,
            }

        # Validated fusion path (when a genuine participant-matched fusion model is loaded)
        bundle = self.fusion_artifact
        model = bundle["model"]
        ordered_mods = bundle["modalities"]  # e.g. ["voice", "handwriting", "gait"]

        vec: list[float] = []
        weights: dict[str, float] = {}
        total_q = 0.0
        usable_count = 0

        for mod in ordered_mods:
            blk = independent_outputs.get(mod)
            if blk is not None and blk.available and blk.raw_score is not None:
                prob = blk.calibrated_probability if blk.is_calibrated and blk.calibrated_probability is not None else blk.raw_score
                q_weight = max(blk.quality_score / 100.0, 0.05)
                vec.extend([float(prob), float(q_weight), 1.0])
                weights[mod] = q_weight
                total_q += q_weight
                usable_count += 1
            else:
                vec.extend([0.5, 0.0, 0.0])  # Missing-modality mask
                weights[mod] = 0.0

        if usable_count == 0:
            return {
                "fusion_status": "unavailable",
                "fusion_strategy": "reliability_aware_late_fusion",
                "unavailable_reason": "No modalities with trained model predictions were supplied for fusion.",
                "missing_data_explanation": "At least one modality with a valid trained prediction is required.",
                "modalities_evaluated": modalities_evaluated,
                "modality_weights": {},
                "combined_score": None,
                "calibrated_probability": None,
                "is_calibrated": False,
                "classification_label": None,
                "reliability_index": None,
                "model_version": bundle.get("model_version"),
            }

        if total_q > 0:
            weights = {k: round(v / total_q, 4) for k, v in weights.items()}

        x_arr = np.array([vec], dtype=np.float64)
        pred_prob = float(model.predict_proba(x_arr)[0, 1])
        is_cal = bool(bundle.get("is_calibrated", False))
        reliability = round(total_q / max(len(ordered_mods), 1), 4)
        label = (
            "elevated_parkinsonian_pattern"
            if pred_prob >= 0.5
            else "within_control_reference_range"
        )

        return {
            "fusion_status": "available",
            "fusion_strategy": bundle.get("fusion_strategy", "reliability_aware_stacking"),
            "unavailable_reason": None,
            "missing_data_explanation": None,
            "modalities_evaluated": modalities_evaluated,
            "modality_weights": weights,
            "combined_score": round(pred_prob, 4),
            "calibrated_probability": round(pred_prob, 4) if is_cal else None,
            "is_calibrated": is_cal,
            "classification_label": label,
            "reliability_index": reliability,
            "model_version": bundle.get("model_version"),
        }
