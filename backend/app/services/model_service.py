"""
Model Registry, Artifact Loading, Live Inference, and SHAP Explainability Service.

Never substitutes hardcoded or mock predictions:
- Reloads serialized Joblib model pipelines trained on real public datasets.
- Aligns input features strictly to the saved training feature schema.
- Computes per-prediction SHAP explanations using the fitted preprocessor + classifier.
- Reports `feature_extraction_only` with `raw_score=None` whenever a workflow lacks
  a compatible trained model artifact.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from app.config import settings
from app.schemas.assessments import ModalityPredictionBlock, ShapFeatureContribution


class LoadedModelBundle:
    """Wrapper around a persisted Joblib model artifact and its SHAP explainer."""

    def __init__(self, workflow_key: str, artifact_path: Path, bundle: dict[str, Any]) -> None:
        self.workflow_key = workflow_key
        self.artifact_path = artifact_path
        self.bundle = bundle
        self.pipeline = bundle["pipeline"]
        self.calibrated_pipeline = bundle.get("calibrated_pipeline")
        self.feature_names: list[str] = list(bundle["feature_names"])
        self.feature_baselines: dict[str, dict[str, float]] = dict(bundle.get("feature_baselines") or {})
        self.model_name: str = str(bundle["model_name"])
        self.model_version: str = str(bundle["model_version"])
        self.dataset_source: str = str(bundle["dataset_source"])
        self.dataset_version: str = str(bundle.get("dataset_version", "v1.0"))
        self.parent_version: str | None = bundle.get("parent_version")
        self.approval_status: str = str(bundle.get("approval_status", "approved_active"))
        self.approved_by: str | None = bundle.get("approved_by")
        self.metrics: dict[str, Any] = dict(bundle.get("metrics", {}))
        self.calibration_metrics: dict[str, Any] = dict(bundle.get("calibration_metrics", {}))
        self.is_calibrated: bool = bool(bundle.get("is_calibrated", False))
        self.trained_at: str = str(bundle.get("trained_at", ""))
        self.notes: str = str(bundle.get("notes", ""))
        self.background_transformed: np.ndarray | None = bundle.get("background_transformed")
        self._explainer: Any = None
        self._build_explainer()

    def _get_preproc_and_clf(self) -> tuple[Any, Any]:
        """Separate preprocessing transformer steps from final classifier."""
        steps = getattr(self.pipeline, "steps", [])
        if not steps:
            return None, self.pipeline
        clf = steps[-1][1]
        # Skip imputer/scaler/smote carefully: transform only through imputer + scaler
        preproc_steps = [
            (name, est)
            for name, est in steps[:-1]
            if name != "smote" and hasattr(est, "transform")
        ]
        return preproc_steps, clf

    def _transform_only(self, df: pd.DataFrame) -> np.ndarray:
        preproc_steps, _ = self._get_preproc_and_clf()
        arr: Any = df
        if preproc_steps:
            for _, est in preproc_steps:
                arr = est.transform(arr)
        return np.asarray(arr, dtype=np.float64)

    def _build_explainer(self) -> None:
        """Initialize an appropriate SHAP explainer for the loaded estimator."""
        _, clf = self._get_preproc_and_clf()
        # Handle CalibratedClassifierCV wrapper by extracting base estimator if available
        target_clf = clf
        if hasattr(clf, "calibrated_classifiers_") and clf.calibrated_classifiers_:
            target_clf = clf.calibrated_classifiers_[0].estimator

        bg = self.background_transformed
        try:
            cls_name = target_clf.__class__.__name__
            if "Forest" in cls_name or "XGB" in cls_name or "GradientBoosting" in cls_name:
                self._explainer = shap.TreeExplainer(target_clf)
                return
            if "LogisticRegression" in cls_name and bg is not None:
                self._explainer = shap.LinearExplainer(target_clf, bg)
                return
            if bg is not None:
                bg_small = bg[: min(25, len(bg))]
                self._explainer = shap.KernelExplainer(
                    lambda x: clf.predict_proba(x)[:, 1], bg_small
                )
        except Exception:
            self._explainer = None

    def predict(
        self,
        modality: str,
        workflow_type: str,
        features: dict[str, float],
        quality_score: float,
        quality_status: str,
        warnings: list[str],
    ) -> ModalityPredictionBlock:
        """Run inference and per-sample SHAP attribution on aligned feature dictionary."""
        row: dict[str, float] = {}
        missing_count = 0
        for fname in self.feature_names:
            val = features.get(fname)
            if val is None or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                row[fname] = np.nan
                missing_count += 1
            else:
                row[fname] = float(val)

        if missing_count > 0:
            warnings = list(warnings) + [
                f"{missing_count} schema features were missing/non-finite and handled via training imputer."
            ]

        df = pd.DataFrame([row], columns=self.feature_names)
        predictor = self.calibrated_pipeline if self.calibrated_pipeline is not None else self.pipeline
        probs = predictor.predict_proba(df)[0]
        raw_score = float(np.clip(probs[1], 0.0, 1.0))

        # Compute SHAP contributions
        shap_items: list[ShapFeatureContribution] = []
        try:
            x_trans = self._transform_only(df)
            if self._explainer is not None:
                sv = self._explainer.shap_values(x_trans, nsamples=60) if isinstance(self._explainer, shap.KernelExplainer) else self._explainer.shap_values(x_trans)
                # Normalize SHAP return shape across shap versions & classifiers
                if isinstance(sv, list):
                    arr_sv = np.asarray(sv[1] if len(sv) > 1 else sv[0])
                else:
                    arr_sv = np.asarray(sv)
                    if arr_sv.ndim == 3:
                        arr_sv = arr_sv[:, :, 1]
                vals_1d = arr_sv[0] if arr_sv.ndim == 2 else arr_sv
                ranked = sorted(
                    zip(self.feature_names, [row[f] if np.isfinite(row[f]) else 0.0 for f in self.feature_names], vals_1d),
                    key=lambda item: abs(float(item[2])),
                    reverse=True,
                )[:6]
                for fname, fval, sval in ranked:
                    sf = float(sval)
                    direction = (
                        "increases_pattern_score"
                        if sf > 1e-4
                        else ("decreases_pattern_score" if sf < -1e-4 else "neutral")
                    )
                    shap_items.append(
                        ShapFeatureContribution(
                            feature=fname,
                            value=round(float(fval), 4),
                            shap_value=round(sf, 5),
                            direction=direction,
                        )
                    )
        except Exception:
            pass

        label = (
            "elevated_parkinsonian_pattern"
            if raw_score >= 0.5
            else "within_control_reference_range"
        )

        return ModalityPredictionBlock(
            modality=modality,  # type: ignore[arg-type]
            available=True,
            workflow_type=workflow_type,
            model_used=self.model_name,
            model_version=self.model_version,
            model_status="trained_and_loaded",
            raw_score=round(raw_score, 4),
            calibrated_probability=round(raw_score, 4) if self.is_calibrated else None,
            is_calibrated=self.is_calibrated,
            classification_label=label,
            quality_score=round(quality_score, 2),
            quality_status=quality_status,  # type: ignore[arg-type]
            warnings=warnings,
            shap_explanations=shap_items,
        )


class ModelManager:
    """Centralized manager loading and serving all trained modality bundles."""

    WORKFLOW_DIRS = {
        "voice_raw": "voice_raw",
        "voice_uci": "voice_uci",
        "voice_uci_470": "voice_uci_470",
        "handwriting": "handwriting",
        "gait_vgrf": "gait_vgrf",
        "gait_pose": "gait_pose",
    }

    def __init__(self, artifacts_dir: Path | None = None) -> None:
        self.artifacts_dir = artifacts_dir or Path(settings.ML_ARTIFACTS_DIR)
        self.bundles: dict[str, LoadedModelBundle] = {}
        self.reload_all()

    def _resolve_active_bundle_path(self, subdir: str) -> Path:
        art_dir = self.artifacts_dir / subdir
        pointer_path = art_dir / "active_pointer.json"
        if pointer_path.exists():
            try:
                ptr = json.loads(pointer_path.read_text(encoding="utf-8"))
                ver = ptr.get("active_version")
                if ver:
                    ver_bundle = art_dir / "versions" / str(ver) / "model_bundle.joblib"
                    if ver_bundle.exists():
                        return ver_bundle
            except Exception:
                pass
        return art_dir / "model_bundle.joblib"

    def reload_all(self) -> None:
        self.bundles.clear()
        for key, subdir in self.WORKFLOW_DIRS.items():
            bundle_path = self._resolve_active_bundle_path(subdir)
            if bundle_path.exists():
                try:
                    raw = joblib.load(bundle_path)
                    self.bundles[key] = LoadedModelBundle(key, bundle_path, raw)
                except Exception as exc:
                    print(f"[ModelManager] Failed loading {bundle_path}: {exc}")

    def switch_active_version(self, workflow_key: str, target_version: str, actor: str) -> LoadedModelBundle:
        """Atomically update active_pointer.json to target immutable version and reload into memory."""
        subdir = self.WORKFLOW_DIRS.get(workflow_key)
        if not subdir:
            raise ValueError(f"Unknown workflow: {workflow_key}")
        art_dir = self.artifacts_dir / subdir
        ver_bundle_path = art_dir / "versions" / target_version / "model_bundle.joblib"
        if not ver_bundle_path.exists():
            raise FileNotFoundError(f"Versioned artifact not found: {ver_bundle_path}")

        raw = joblib.load(ver_bundle_path)
        raw["approval_status"] = "approved_active"
        raw["approved_by"] = actor
        joblib.dump(raw, ver_bundle_path)
        joblib.dump(raw, art_dir / "model_bundle.joblib")

        from datetime import datetime, timezone

        (art_dir / "active_pointer.json").write_text(
            json.dumps(
                {
                    "active_version": target_version,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "updated_by": actor,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        loaded = LoadedModelBundle(workflow_key, ver_bundle_path, raw)
        self.bundles[workflow_key] = loaded
        return loaded

    def get(self, key: str) -> LoadedModelBundle | None:
        return self.bundles.get(key)

    def status_summary(self) -> dict[str, bool]:
        return {key: (key in self.bundles) for key in self.WORKFLOW_DIRS}

    def list_registry_records(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for key, b in self.bundles.items():
            modality = "voice" if key.startswith("voice") else ("gait" if key.startswith("gait") else key)
            records.append(
                {
                    "modality": modality,
                    "workflow_name": key,
                    "model_name": b.model_name,
                    "model_version": b.model_version,
                    "dataset_source": b.dataset_source,
                    "dataset_version": b.dataset_version,
                    "parent_version": b.parent_version,
                    "approval_status": b.approval_status,
                    "approved_by": b.approved_by,
                    "feature_baselines": b.feature_baselines,
                    "artifact_path": str(b.artifact_path),
                    "feature_schema": b.feature_names,
                    "metrics": b.metrics,
                    "calibration_metrics": b.calibration_metrics,
                    "is_calibrated": b.is_calibrated,
                    "is_active": True,
                    "trained_at": b.trained_at,
                    "notes": b.notes,
                }
            )
        return records


model_manager = ModelManager()
