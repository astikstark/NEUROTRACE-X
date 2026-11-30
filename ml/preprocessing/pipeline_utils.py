"""
Leakage-free preprocessing, participant-grouped splitting, and pipeline construction.

Guarantees:
1. Participant-level splitting (GroupShuffleSplit / StratifiedGroupKFold) so the same
   participant NEVER appears in both training and validation/test folds.
2. Imputation, scaling (RobustScaler / StandardScaler), and SMOTE resampling wrapped
   strictly inside imblearn/sklearn training Pipelines so statistics are fit ONLY on
   training folds.
3. Missing-value and outlier diagnostic summaries for EDA reports.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.preprocessing import RobustScaler, StandardScaler


def participant_train_val_test_split(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Split dataset indices into train / val / test at the participant level (zero overlap).
    Uses StratifiedGroupKFold or GroupShuffleSplit depending on group count & class balance.
    """
    unique_groups = np.unique(groups)
    n_groups = len(unique_groups)
    if n_groups < 5:
        raise ValueError(f"Too few unique participants ({n_groups}) for grouped train/val/test split.")

    test_ratio = max(1.0 - train_ratio - val_ratio, 0.10)
    holdout_ratio = val_ratio + test_ratio

    # First split: train vs (val+test), stratified by class at participant level when possible
    best_split = None
    best_diff = 999.0
    target_pos_rate = float(np.mean(y))
    gss1 = GroupShuffleSplit(n_splits=25, test_size=holdout_ratio, random_state=random_state)
    for tr_idx, hv_idx in gss1.split(X, y, groups):
        if len(np.unique(y[tr_idx])) < 2 or len(np.unique(y[hv_idx])) < 2:
            continue
        diff = abs(float(np.mean(y[hv_idx])) - target_pos_rate) + abs(float(np.mean(y[tr_idx])) - target_pos_rate)
        if diff < best_diff:
            best_diff = diff
            best_split = (tr_idx, hv_idx)

    if best_split is None:
        gss_fallback = GroupShuffleSplit(n_splits=1, test_size=holdout_ratio, random_state=random_state)
        train_idx, holdout_idx = next(gss_fallback.split(X, y, groups))
    else:
        train_idx, holdout_idx = best_split

    # Verify zero participant overlap
    assert set(groups[train_idx]).isdisjoint(set(groups[holdout_idx])), "Participant leakage in split 1!"

    # Second split: holdout -> val / test
    holdout_groups = groups[holdout_idx]
    holdout_y = y[holdout_idx]
    rel_test = test_ratio / max(holdout_ratio, 1e-6)
    best_hv = None
    best_hv_diff = 999.0
    gss2 = GroupShuffleSplit(n_splits=25, test_size=rel_test, random_state=random_state + 1)
    for v_rel, t_rel in gss2.split(X.iloc[holdout_idx], holdout_y, holdout_groups):
        v_idx = holdout_idx[v_rel]
        t_idx = holdout_idx[t_rel]
        if len(np.unique(y[v_idx])) < 2 or len(np.unique(y[t_idx])) < 2:
            continue
        diff = abs(float(np.mean(y[v_idx])) - target_pos_rate) + abs(float(np.mean(y[t_idx])) - target_pos_rate)
        if diff < best_hv_diff:
            best_hv_diff = diff
            best_hv = (v_idx, t_idx)

    if best_hv is None:
        gss2_fb = GroupShuffleSplit(n_splits=1, test_size=rel_test, random_state=random_state + 1)
        v_rel, t_rel = next(gss2_fb.split(X.iloc[holdout_idx], holdout_y, holdout_groups))
        val_idx = holdout_idx[v_rel]
        test_idx = holdout_idx[t_rel]
    else:
        val_idx, test_idx = best_hv

    # Double-check all three sets are mutually participant-disjoint
    g_tr, g_va, g_te = set(groups[train_idx]), set(groups[val_idx]), set(groups[test_idx])
    assert g_tr.isdisjoint(g_va) and g_tr.isdisjoint(g_te) and g_va.isdisjoint(g_te), "Participant overlap!"

    return train_idx, val_idx, test_idx


def build_training_pipeline(
    estimator: Any,
    use_smote: bool = True,
    scaler_type: str = "robust",
    k_neighbors: int = 3,
    random_state: int = 42,
) -> ImbPipeline:
    """
    Create a leakage-free pipeline: Imputer -> Scaler -> (optional SMOTE) -> Classifier.
    SMOTE runs strictly during `.fit()` on training folds only, never on validation/test.
    """
    scaler = RobustScaler() if scaler_type == "robust" else StandardScaler()
    steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", scaler),
    ]
    if use_smote:
        steps.append(("smote", SMOTE(k_neighbors=k_neighbors, random_state=random_state)))
    steps.append(("clf", estimator))
    return ImbPipeline(steps=steps)


def get_grouped_cv_splitter(groups: np.ndarray, n_splits: int = 5) -> StratifiedGroupKFold:
    """Return StratifiedGroupKFold bounded by available unique participants."""
    n_unique = len(np.unique(groups))
    k = max(2, min(n_splits, n_unique // 2 if n_unique >= 4 else 2))
    return StratifiedGroupKFold(n_splits=k)


def summarize_dataset_eda(df: pd.DataFrame, feature_cols: list[str], label_col: str) -> dict[str, Any]:
    """Generate structured EDA statistics (missing values, class balance, outlier counts)."""
    missing_counts = df[feature_cols].isna().sum()
    missing_total = int(missing_counts.sum())
    class_dist = {str(k): int(v) for k, v in df[label_col].value_counts().to_dict().items()}

    # IQR outlier count across numeric columns
    outlier_cols: dict[str, int] = {}
    for col in feature_cols[:30]:
        s = df[col].dropna()
        if len(s) < 4:
            continue
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        if iqr > 0:
            n_out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
            if n_out > 0:
                outlier_cols[col] = n_out

    return {
        "n_samples": int(len(df)),
        "n_features": int(len(feature_cols)),
        "missing_values_total": missing_total,
        "class_distribution": class_dist,
        "top_outlier_columns": dict(sorted(outlier_cols.items(), key=lambda x: -x[1])[:10]),
    }
