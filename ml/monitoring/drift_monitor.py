"""
Input Data Quality & Feature Drift Monitoring Engine (Requirements 8 & 9).

Computes training reference feature distributions (mean, std, median, q05, q95)
strictly from training partitions, and evaluates incoming inference requests for:
- Missing feature ratio
- Feature z-score shift & out-of-quantile ratio
- Input signal quality degradation
- Potential model degradation flags requiring administrator investigation
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def compute_training_feature_baselines(
    X_train: pd.DataFrame, feature_names: list[str]
) -> dict[str, dict[str, float]]:
    """Compute reference univariate distributions strictly from training partition."""
    baselines: dict[str, dict[str, float]] = {}
    for col in feature_names:
        if col not in X_train.columns:
            continue
        series = pd.to_numeric(X_train[col], errors="coerce").dropna()
        if series.empty:
            baselines[col] = {"mean": 0.0, "std": 1.0, "median": 0.0, "q05": 0.0, "q95": 0.0}
            continue
        arr = series.to_numpy(dtype=np.float64)
        std = float(np.std(arr))
        baselines[col] = {
            "mean": round(float(np.mean(arr)), 6),
            "std": round(std if std > 1e-8 else 1.0, 6),
            "median": round(float(np.median(arr)), 6),
            "q05": round(float(np.quantile(arr, 0.05)), 6),
            "q95": round(float(np.quantile(arr, 0.95)), 6),
        }
    return baselines


def evaluate_inference_drift(
    features: dict[str, float],
    feature_names: list[str],
    baselines: dict[str, dict[str, float]] | None,
    quality_score: float,
    prediction_score: float | None,
) -> dict[str, Any]:
    """
    Evaluate single inference input against training baselines for drift & degradation risk.
    """
    n_total = max(len(feature_names), 1)
    missing_count = 0
    z_scores: list[tuple[str, float, float, float]] = []
    out_of_range = 0
    checked = 0

    for fname in feature_names:
        raw_val = features.get(fname)
        if raw_val is None or not isinstance(raw_val, (int, float)) or not math.isfinite(float(raw_val)):
            missing_count += 1
            continue
        val = float(raw_val)
        if baselines and fname in baselines:
            ref = baselines[fname]
            mean = float(ref.get("mean", 0.0))
            std = max(float(ref.get("std", 1.0)), 1e-6)
            q05 = float(ref.get("q05", mean - 2.0 * std))
            q95 = float(ref.get("q95", mean + 2.0 * std))
            z = min(abs(val - mean) / std, 15.0)
            z_scores.append((fname, z, val, mean))
            if val < q05 or val > q95:
                out_of_range += 1
            checked += 1

    missing_ratio = float(missing_count / n_total)
    out_of_range_ratio = float(out_of_range / max(checked, 1)) if checked > 0 else 0.0
    drift_score = float(np.mean([item[1] for item in z_scores])) if z_scores else 0.0

    reasons: list[str] = []
    drift_flagged = False
    degradation_flagged = False

    if out_of_range_ratio >= 0.35:
        drift_flagged = True
        reasons.append(f"{out_of_range_ratio * 100:.1f}% of features outside training 5th-95th percentile.")
    if drift_score >= 3.0:
        drift_flagged = True
        reasons.append(f"Mean feature |z|-shift elevated ({drift_score:.2f} >= 3.0).")
    if missing_ratio >= 0.25:
        drift_flagged = True
        degradation_flagged = True
        reasons.append(f"High missing feature rate ({missing_ratio * 100:.1f}%).")
    if quality_score < 50.0:
        degradation_flagged = True
        reasons.append(f"Poor input recording quality ({quality_score:.1f}/100 < 50).")
    if drift_flagged and quality_score < 65.0:
        degradation_flagged = True
        reasons.append("Combined input drift and reduced signal quality may degrade reliability.")

    top_drifted = [
        {"feature": name, "z_score": round(z, 3), "value": round(val, 4), "train_mean": round(mean, 4)}
        for name, z, val, mean in sorted(z_scores, key=lambda x: -x[1])[:5]
        if z >= 1.5
    ]

    return {
        "input_quality_score": round(float(quality_score), 2),
        "missing_feature_ratio": round(missing_ratio, 4),
        "drift_score": round(drift_score, 4),
        "out_of_range_ratio": round(out_of_range_ratio, 4),
        "prediction_score": round(float(prediction_score), 4) if prediction_score is not None else None,
        "drift_flagged": drift_flagged,
        "degradation_flagged": degradation_flagged,
        "flag_reason": " ".join(reasons) if reasons else None,
        "top_drifted_features": top_drifted,
    }
