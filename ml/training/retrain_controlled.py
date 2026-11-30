"""
Controlled Manual Retraining & Independent Evaluation Gate (Requirements 10, 11, 12).

Medical AI Safeguards:
1. Refuses retraining unless BOTH `consent_verified=True` and `ground_truth_verified=True`.
   Never accepts unverified model predictions as ground-truth labels.
2. Evaluates BOTH the existing active model and the candidate retrained model side-by-side
   on the exact same held-out `independent_test_set.joblib`.
3. Enforces predefined promotion gates (ROC-AUC, F1, Sensitivity, Specificity, Calibration Brier).
4. Saves candidate under `versions/<new_version>/` as `pending_review` (if gates pass) or
   `rejected_failed_gate` (if gates fail) — NEVER replaces the active model automatically.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict

from ml.evaluation.metrics_eval import evaluate_binary_classifier
from ml.monitoring.drift_monitor import compute_training_feature_baselines
from ml.preprocessing.pipeline_utils import (
    build_training_pipeline,
    get_grouped_cv_splitter,
)
from ml.training.common import _candidate_estimators

SAFE_VER_RE = re.compile(r"^[A-Za-z0-9._-]{2,48}$")


class ControlledRetrainError(ValueError):
    """Raised when retraining fails consent, ground-truth, schema, or data-integrity checks."""


def evaluate_promotion_gates(
    active_metrics: dict[str, Any],
    candidate_metrics: dict[str, Any],
) -> tuple[bool, list[dict[str, Any]]]:
    """
    Evaluate candidate model against predefined clinical screening promotion criteria
    using independent held-out test set metrics.
    """
    act_auc = float(active_metrics.get("roc_auc") or 0.5)
    cand_auc = float(candidate_metrics.get("roc_auc") or 0.0)
    act_f1 = float(active_metrics.get("f1_score") or 0.5)
    cand_f1 = float(candidate_metrics.get("f1_score") or 0.0)
    cand_sens = float(candidate_metrics.get("sensitivity") or 0.0)
    act_spec = float(active_metrics.get("specificity") or 0.0)
    cand_spec = float(candidate_metrics.get("specificity") or 0.0)
    act_brier = float(active_metrics.get("calibration", {}).get("brier_score") or 0.25)
    cand_brier = float(candidate_metrics.get("calibration", {}).get("brier_score") or 0.50)

    gates = [
        {
            "gate": "min_roc_auc_retained",
            "criterion": f"ROC-AUC >= {max(0.55, round(act_auc - 0.02, 4))}",
            "active_value": round(act_auc, 4),
            "candidate_value": round(cand_auc, 4),
            "passed": bool(cand_auc >= max(0.55, act_auc - 0.02)),
        },
        {
            "gate": "min_f1_retained",
            "criterion": f"F1 >= {max(0.50, round(act_f1 - 0.03, 4))}",
            "active_value": round(act_f1, 4),
            "candidate_value": round(cand_f1, 4),
            "passed": bool(cand_f1 >= max(0.50, act_f1 - 0.03)),
        },
        {
            "gate": "minimum_sensitivity",
            "criterion": "Sensitivity >= 0.60",
            "active_value": round(float(active_metrics.get("sensitivity") or 0.0), 4),
            "candidate_value": round(cand_sens, 4),
            "passed": bool(cand_sens >= 0.60),
        },
        {
            "gate": "specificity_guard",
            "criterion": "Specificity > 0.0 if active > 0.0",
            "active_value": round(act_spec, 4),
            "candidate_value": round(cand_spec, 4),
            "passed": bool(cand_spec > 0.0 if act_spec > 0.0 else True),
        },
        {
            "gate": "calibration_brier_guard",
            "criterion": f"Brier <= {round(act_brier + 0.04, 4)}",
            "active_value": round(act_brier, 4),
            "candidate_value": round(cand_brier, 4),
            "passed": bool(cand_brier <= act_brier + 0.04),
        },
    ]
    all_passed = all(g["passed"] for g in gates)
    return all_passed, gates


def execute_controlled_retrain(
    workflow_key: str,
    new_df: pd.DataFrame,
    new_version: str,
    dataset_version: str,
    dataset_source: str,
    consent_verified: bool,
    ground_truth_verified: bool,
    initiated_by: str,
    artifacts_root: Path,
    notes: str = "",
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Train a candidate version on newly supplied, consented, ground-truth-labelled data,
    re-evaluate both active & candidate on independent test data, and store as
    pending_review or rejected_failed_gate (NEVER active automatically).
    """
    if not consent_verified:
        raise ControlledRetrainError(
            "Retraining blocked: explicit participant consent verification (consent_verified=True) is required."
        )
    if not ground_truth_verified:
        raise ControlledRetrainError(
            "Retraining blocked: ground_truth_verified=True is required. "
            "Unverified model predictions cannot be used as training labels."
        )
    if not SAFE_VER_RE.match(new_version):
        raise ControlledRetrainError("new_version must be 2-48 alphanumeric, '.', '_', or '-' characters.")
    if not dataset_version.strip():
        raise ControlledRetrainError("dataset_version must be specified.")

    art_dir = artifacts_root / workflow_key
    ver_dir = art_dir / "versions" / new_version
    if ver_dir.exists():
        raise ControlledRetrainError(f"Model version '{new_version}' already exists for '{workflow_key}'.")

    active_bundle_path = art_dir / "model_bundle.joblib"
    indep_test_path = art_dir / "independent_test_set.joblib"
    if not active_bundle_path.exists() or not indep_test_path.exists():
        raise ControlledRetrainError(
            f"Active bundle or independent test split missing for workflow '{workflow_key}'."
        )

    active_bundle = joblib.load(active_bundle_path)
    indep_test = joblib.load(indep_test_path)
    feature_names: list[str] = list(active_bundle["feature_names"])

    required_cols = {"participant_id", "label", *feature_names}
    missing_cols = [c for c in required_cols if c not in new_df.columns]
    if missing_cols:
        raise ControlledRetrainError(
            f"Retraining dataset is missing required schema columns (showing up to 8): {missing_cols[:8]}"
        )

    clean_df = new_df.copy()
    groups_new = clean_df["participant_id"].astype(str).to_numpy()
    y_new = pd.to_numeric(clean_df["label"], errors="coerce").to_numpy()
    if np.any(~np.isin(y_new, [0, 1])):
        raise ControlledRetrainError("Label column must contain only binary ground-truth values 0 and 1.")
    y_new = y_new.astype(int)

    # Zero-leakage check against held-out independent test participants
    test_groups_set = set(str(g) for g in indep_test["groups_test"])
    overlap = set(groups_new).intersection(test_groups_set)
    if overlap:
        raise ControlledRetrainError(
            f"Data leakage blocked: {len(overlap)} participant_id(s) overlap with the held-out independent test set."
        )

    if len(np.unique(groups_new)) < 5 or len(np.unique(y_new)) < 2 or len(clean_df) < 20:
        raise ControlledRetrainError(
            "Insufficient labelled retraining data: require >=20 rows, >=5 unique participants, and both classes (0 and 1)."
        )

    X_new = clean_df[feature_names].copy()

    min_cls = int(min(np.sum(y_new == 0), np.sum(y_new == 1)))
    use_smote = min_cls >= 4
    k_neighbors = min(3, max(1, min_cls - 1)) if use_smote else 1
    cv_splitter = get_grouped_cv_splitter(groups_new, n_splits=5)

    best_name = ""
    best_sel = -999.0
    best_pipe = None

    for name, est in _candidate_estimators(random_state=random_state).items():
        pipe = build_training_pipeline(
            estimator=est,
            use_smote=use_smote,
            scaler_type="standard",
            k_neighbors=k_neighbors,
            random_state=random_state,
        )
        try:
            oof_probs = cross_val_predict(
                pipe, X_new, y_new, groups=groups_new, cv=cv_splitter, method="predict_proba"
            )[:, 1]
            cv_m = evaluate_binary_classifier(y_new, oof_probs)
        except Exception:
            cv_m = {}
        pipe.fit(X_new, y_new)
        cv_auc = cv_m.get("roc_auc") or cv_m.get("f1_score") or 0.0
        cv_brier = cv_m.get("calibration", {}).get("brier_score", 0.25)
        score = float(cv_auc) - 0.35 * float(cv_brier)
        if score > best_sel:
            best_sel = score
            best_name = name
            best_pipe = pipe

    # Re-evaluate BOTH active and candidate models side-by-side on independent test data
    X_indep = indep_test["X_test"][feature_names]
    y_indep = np.asarray(indep_test["y_test"], dtype=int)

    act_pred = active_bundle.get("calibrated_pipeline") or active_bundle["pipeline"]
    active_indep_metrics = evaluate_binary_classifier(y_indep, act_pred.predict_proba(X_indep)[:, 1])
    cand_indep_metrics = evaluate_binary_classifier(y_indep, best_pipe.predict_proba(X_indep)[:, 1])

    passed_gates, gate_details = evaluate_promotion_gates(active_indep_metrics, cand_indep_metrics)
    approval_status = "pending_review" if passed_gates else "rejected_failed_gate"
    is_calibrated = bool(cand_indep_metrics["calibration"]["calibration_acceptable"])
    trained_at = datetime.now(timezone.utc).isoformat()
    feature_baselines = compute_training_feature_baselines(X_new, feature_names)

    # Background sample for SHAP
    bg_arr = X_new.copy()
    for step_name, est in best_pipe.steps[:-1]:
        if step_name != "smote" and hasattr(est, "transform"):
            bg_arr = est.transform(bg_arr)
    bg_np = np.asarray(bg_arr, dtype=np.float64)[: min(40, len(X_new))]

    cand_bundle = {
        "workflow_key": workflow_key,
        "pipeline": best_pipe,
        "calibrated_pipeline": None,
        "feature_names": feature_names,
        "feature_baselines": feature_baselines,
        "model_name": best_name,
        "model_version": new_version,
        "dataset_source": dataset_source,
        "dataset_version": dataset_version,
        "parent_version": str(active_bundle["model_version"]),
        "approval_status": approval_status,
        "approved_by": None,
        "metrics": cand_indep_metrics,
        "calibration_metrics": cand_indep_metrics["calibration"],
        "is_calibrated": is_calibrated,
        "trained_at": trained_at,
        "background_transformed": bg_np,
        "notes": notes or f"Controlled manual retrain initiated by {initiated_by}.",
    }

    ver_dir.mkdir(parents=True, exist_ok=True)
    ver_bundle_path = ver_dir / "model_bundle.joblib"
    joblib.dump(cand_bundle, ver_bundle_path)

    comparison = {
        "independent_test_samples": int(len(y_indep)),
        "active_version": str(active_bundle["model_version"]),
        "active_metrics": active_indep_metrics,
        "candidate_version": new_version,
        "candidate_metrics": cand_indep_metrics,
    }
    (ver_dir / "metadata.json").write_text(
        json.dumps(
            {
                "workflow_key": workflow_key,
                "model_name": best_name,
                "model_version": new_version,
                "dataset_source": dataset_source,
                "dataset_version": dataset_version,
                "parent_version": str(active_bundle["model_version"]),
                "approval_status": approval_status,
                "passed_gates": passed_gates,
                "gate_summary": gate_details,
                "comparison_metrics": comparison,
                "metrics": cand_indep_metrics,
                "calibration_metrics": cand_indep_metrics["calibration"],
                "is_calibrated": is_calibrated,
                "feature_names": feature_names,
                "feature_baselines": feature_baselines,
                "trained_at": trained_at,
                "notes": cand_bundle["notes"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "workflow_name": workflow_key,
        "model_name": best_name,
        "model_version": new_version,
        "parent_version": str(active_bundle["model_version"]),
        "dataset_source": dataset_source,
        "dataset_version": dataset_version,
        "artifact_path": str(ver_bundle_path),
        "feature_names": feature_names,
        "feature_baselines": feature_baselines,
        "metrics": cand_indep_metrics,
        "calibration_metrics": cand_indep_metrics["calibration"],
        "is_calibrated": is_calibrated,
        "approval_status": approval_status,
        "passed_gates": passed_gates,
        "gate_summary": gate_details,
        "comparison_metrics": comparison,
        "trained_at": trained_at,
        "notes": cand_bundle["notes"],
    }
