"""
Shared Model Comparison, Calibration Verification, EDA Plotting, and Persistence Utilities.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from ml.evaluation.metrics_eval import evaluate_binary_classifier
from ml.monitoring.drift_monitor import compute_training_feature_baselines
from ml.preprocessing.pipeline_utils import (
    build_training_pipeline,
    get_grouped_cv_splitter,
    participant_train_val_test_split,
    summarize_dataset_eda,
)


def generate_eda_plots(
    X: pd.DataFrame,
    y: np.ndarray,
    feature_names: list[str],
    out_dir: Path,
    prefix: str,
    title_prefix: str,
) -> dict[str, Any]:
    """Generate class distribution, correlation heatmap, and 2D PCA EDA plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    eda_stats = summarize_dataset_eda(
        X.assign(__label=y), feature_cols=feature_names, label_col="__label"
    )

    sns.set_theme(style="darkgrid")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    fig.patch.set_facecolor("#0A1628")
    for ax in axes:
        ax.set_facecolor("#0F172A")
        ax.tick_params(colors="#CBD5E1", labelsize=8)
        ax.title.set_color("#F8FAFC")
        ax.xaxis.label.set_color("#CBD5E1")
        ax.yaxis.label.set_color("#CBD5E1")

    # 1. Class distribution
    counts = pd.Series(y).value_counts().sort_index()
    labels_txt = ["Control (0)" if k == 0 else "PD Cohort (1)" for k in counts.index]
    axes[0].bar(labels_txt, counts.values, color=["#06B6D4", "#3B82F6"])
    axes[0].set_title(f"{title_prefix}: Class Distribution")
    axes[0].set_ylabel("Samples")

    # 2. Top-10 correlated features heatmap
    top_cols = feature_names[: min(10, len(feature_names))]
    corr = X[top_cols].fillna(X[top_cols].median()).corr()
    sns.heatmap(corr, ax=axes[1], cmap="coolwarm", center=0, cbar=False, xticklabels=True, yticklabels=True)
    axes[1].set_title(f"{title_prefix}: Feature Correlation")
    axes[1].tick_params(axis="x", rotation=45, labelsize=7)
    axes[1].tick_params(axis="y", rotation=0, labelsize=7)

    # 3. 2D PCA projection (fit purely for EDA visualization)
    imp = SimpleImputer(strategy="median")
    scl = RobustScaler()
    x_viz = scl.fit_transform(imp.fit_transform(X[feature_names]))
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(x_viz)
    for cls_val, color, name in [(0, "#06B6D4", "Control"), (1, "#F43F5E", "PD")]:
        mask = y == cls_val
        if np.any(mask):
            axes[2].scatter(coords[mask, 0], coords[mask, 1], c=color, label=name, alpha=0.75, s=28)
    axes[2].legend(fontsize=8)
    axes[2].set_title(f"{title_prefix}: PCA (Var={pca.explained_variance_ratio_.sum():.2f})")
    axes[2].set_xlabel("PC1")
    axes[2].set_ylabel("PC2")

    fig.tight_layout()
    eda_path = out_dir / f"{prefix}_eda.png"
    fig.savefig(eda_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    eda_stats["eda_plot"] = str(eda_path)
    return eda_stats


def _candidate_estimators(random_state: int = 42) -> dict[str, Any]:
    return {
        "LogisticRegression": LogisticRegression(max_iter=4000, C=0.1, solver="lbfgs", random_state=random_state),
        "SVM_RBF": CalibratedClassifierCV(SVC(C=1.5, kernel="rbf", random_state=random_state), cv=3, ensemble=False),
        "RandomForest": RandomForestClassifier(
            n_estimators=220, max_depth=8, min_samples_leaf=2, random_state=random_state, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=180,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=1,
        ),
    }


def _plot_evaluation_curves(
    y_test: np.ndarray,
    model_probs: dict[str, np.ndarray],
    best_name: str,
    cm_dict: dict[str, int],
    out_dir: Path,
    prefix: str,
    title_prefix: str,
) -> Path:
    """Save ROC curve, PR curve, and Confusion Matrix visual report."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    fig.patch.set_facecolor("#0A1628")
    for ax in axes:
        ax.set_facecolor("#0F172A")
        ax.tick_params(colors="#CBD5E1", labelsize=8)
        ax.title.set_color("#F8FAFC")
        ax.xaxis.label.set_color("#CBD5E1")
        ax.yaxis.label.set_color("#CBD5E1")

    if len(np.unique(y_test)) == 2:
        for name, probs in model_probs.items():
            RocCurveDisplay.from_predictions(y_test, probs, name=name, ax=axes[0])
            PrecisionRecallDisplay.from_predictions(y_test, probs, name=name, ax=axes[1])
    axes[0].set_title(f"{title_prefix}: Test ROC Curves")
    axes[1].set_title(f"{title_prefix}: Test PR Curves")

    cm_mat = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
    sns.heatmap(
        cm_mat,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=axes[2],
        xticklabels=["Pred Ctrl", "Pred PD"],
        yticklabels=["True Ctrl", "True PD"],
        cbar=False,
    )
    axes[2].set_title(f"Best ({best_name}) Confusion Matrix")

    fig.tight_layout()
    eval_path = out_dir / f"{prefix}_eval.png"
    fig.savefig(eval_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return eval_path


def _plot_shap_summary(
    best_pipeline: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    feature_names: list[str],
    out_dir: Path,
    prefix: str,
    title_prefix: str,
) -> tuple[list[dict[str, Any]], str | None]:
    """Compute global SHAP feature importance on test samples and plot top-12 drivers."""
    steps = getattr(best_pipeline, "steps", [])
    preproc_steps = [(n, s) for n, s in steps[:-1] if n != "smote" and hasattr(s, "transform")]
    clf = steps[-1][1]
    if hasattr(clf, "calibrated_classifiers_") and clf.calibrated_classifiers_:
        clf = clf.calibrated_classifiers_[0].estimator

    x_tr = X_train[feature_names]
    x_te = X_test[feature_names]
    for _, est in preproc_steps:
        x_tr = est.transform(x_tr)
        x_te = est.transform(x_te)
    x_tr_np = np.asarray(x_tr, dtype=np.float64)
    x_te_np = np.asarray(x_te, dtype=np.float64)

    top_features: list[dict[str, Any]] = []
    shap_plot_path: str | None = None
    try:
        cls_name = clf.__class__.__name__
        if "Forest" in cls_name or "XGB" in cls_name or "GradientBoosting" in cls_name:
            explainer = shap.TreeExplainer(clf)
            sv = explainer.shap_values(x_te_np)
        elif "LogisticRegression" in cls_name:
            explainer = shap.LinearExplainer(clf, x_tr_np)
            sv = explainer.shap_values(x_te_np)
        else:
            bg = x_tr_np[: min(25, len(x_tr_np))]
            explainer = shap.KernelExplainer(lambda z: clf.predict_proba(z)[:, 1], bg)
            sv = explainer.shap_values(x_te_np[: min(20, len(x_te_np))], nsamples=60)

        if isinstance(sv, list):
            arr = np.asarray(sv[1] if len(sv) > 1 else sv[0])
        else:
            arr = np.asarray(sv)
            if arr.ndim == 3:
                arr = arr[:, :, 1]

        mean_abs = np.mean(np.abs(arr), axis=0)
        order = np.argsort(mean_abs)[::-1][:12]
        top_features = [
            {"feature": feature_names[i], "mean_abs_shap": round(float(mean_abs[i]), 5)}
            for i in order
        ]

        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        fig.patch.set_facecolor("#0A1628")
        ax.set_facecolor("#0F172A")
        names_ord = [feature_names[i] for i in order[::-1]]
        vals_ord = [float(mean_abs[i]) for i in order[::-1]]
        ax.barh(names_ord, vals_ord, color="#0EA5E9")
        ax.set_title(f"{title_prefix}: Global SHAP Mean |Impact|", color="#F8FAFC")
        ax.set_xlabel("Mean |SHAP value|", color="#CBD5E1")
        ax.tick_params(colors="#CBD5E1", labelsize=8)
        fig.tight_layout()
        p = out_dir / f"{prefix}_shap.png"
        fig.savefig(p, dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)
        shap_plot_path = str(p)
    except Exception as exc:
        print(f"  [WARN] SHAP summary failed for {prefix}: {exc}")

    return top_features, shap_plot_path


def run_modality_training_pipeline(
    workflow_key: str,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    feature_names: list[str],
    dataset_source: str,
    model_version: str,
    artifacts_root: Path,
    reports_root: Path,
    title_prefix: str,
    notes: str = "",
    dataset_version: str = "v1.0",
    parent_version: str | None = None,
    approval_status: str = "approved_active",
    approved_by: str = "initial_validation_gate",
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Execute leakage-free grouped split, 4-model comparison, calibration check,
    SHAP analysis, report plotting, and Joblib artifact serialization.
    """
    out_art_dir = artifacts_root / workflow_key
    out_art_dir.mkdir(parents=True, exist_ok=True)
    reports_root.mkdir(parents=True, exist_ok=True)

    # 1. EDA
    eda_stats = generate_eda_plots(X, y, feature_names, reports_root, workflow_key, title_prefix)

    # 2. Participant-level 70/15/15 split
    tr_idx, va_idx, te_idx = participant_train_val_test_split(X, y, groups, random_state=random_state)
    X_tr, y_tr, g_tr = X.iloc[tr_idx][feature_names], y[tr_idx], groups[tr_idx]
    X_va, y_va = X.iloc[va_idx][feature_names], y[va_idx]
    X_te, y_te = X.iloc[te_idx][feature_names], y[te_idx]

    # Determine safe SMOTE k_neighbors from minority count in training fold
    min_cls_count = int(min(np.sum(y_tr == 0), np.sum(y_tr == 1)))
    use_smote = min_cls_count >= 4
    k_neighbors = min(3, max(1, min_cls_count - 1)) if use_smote else 1

    # 3. Train & compare 4 candidate architectures with participant-grouped CV
    cv_splitter = get_grouped_cv_splitter(g_tr, n_splits=5)
    candidates = _candidate_estimators(random_state=random_state)
    comparison: dict[str, Any] = {}
    fitted_pipelines: dict[str, Any] = {}
    test_probs_map: dict[str, np.ndarray] = {}

    best_name = ""
    best_val_score = -1.0

    for name, est in candidates.items():
        pipe = build_training_pipeline(
            estimator=est,
            use_smote=use_smote,
            scaler_type="standard",
            k_neighbors=k_neighbors,
            random_state=random_state,
        )
        # Out-of-fold CV on training partition
        try:
            oof_probs = cross_val_predict(
                pipe, X_tr, y_tr, groups=g_tr, cv=cv_splitter, method="predict_proba"
            )[:, 1]
            cv_metrics = evaluate_binary_classifier(y_tr, oof_probs)
        except Exception:
            cv_metrics = {}

        # Fit on full training partition
        pipe.fit(X_tr, y_tr)
        val_probs = pipe.predict_proba(X_va)[:, 1]
        val_metrics = evaluate_binary_classifier(y_va, val_probs)
        te_probs = pipe.predict_proba(X_te)[:, 1]
        te_metrics = evaluate_binary_classifier(y_te, te_probs)

        fitted_pipelines[name] = pipe
        test_probs_map[name] = te_probs
        comparison[name] = {
            "cv_train": cv_metrics,
            "val": val_metrics,
            "test": te_metrics,
        }

        # Select using grouped CV + validation ROC-AUC & calibration Brier penalty
        cv_score = cv_metrics.get("roc_auc") or cv_metrics.get("f1_score") or 0.0
        val_score = val_metrics.get("roc_auc") or val_metrics.get("f1_score") or 0.0
        cv_brier = cv_metrics.get("calibration", {}).get("brier_score", 0.25)
        val_brier = val_metrics.get("calibration", {}).get("brier_score", 0.25)
        sel_metric = 0.60 * float(cv_score) + 0.40 * float(val_score) - 0.35 * (0.60 * float(cv_brier) + 0.40 * float(val_brier))
        if sel_metric > best_val_score:
            best_val_score = sel_metric
            best_name = name

    best_pipe = fitted_pipelines[best_name]
    best_test_metrics = comparison[best_name]["test"]

    # 4. Evaluate calibration (and test sigmoid calibration on val if needed)
    raw_cal = best_test_metrics["calibration"]
    is_calibrated = bool(raw_cal["calibration_acceptable"])
    calibrated_pipe = None
    final_test_metrics = best_test_metrics

    # Attempt post-hoc sigmoid calibration on validation set if sample size allows (>= 12 val samples & both classes)
    if not is_calibrated and len(y_va) >= 12 and len(np.unique(y_va)) == 2:
        try:
            cal_clf = CalibratedClassifierCV(best_pipe, method="sigmoid", cv="prefit")
            cal_clf.fit(X_va, y_va)
            cal_te_probs = cal_clf.predict_proba(X_te)[:, 1]
            cal_te_metrics = evaluate_binary_classifier(y_te, cal_te_probs)
            if cal_te_metrics["calibration"]["brier_score"] < raw_cal["brier_score"]:
                calibrated_pipe = cal_clf
                final_test_metrics = cal_te_metrics
                is_calibrated = bool(cal_te_metrics["calibration"]["calibration_acceptable"])
                test_probs_map[f"{best_name}_Calibrated"] = cal_te_probs
        except Exception:
            pass

    # 5. Plot ROC / PR / Confusion Matrix + SHAP Global Importance
    eval_plot_path = _plot_evaluation_curves(
        y_te,
        test_probs_map,
        best_name,
        final_test_metrics["confusion_matrix"],
        reports_root,
        workflow_key,
        title_prefix,
    )
    shap_top, shap_plot_path = _plot_shap_summary(
        best_pipe, X_tr, X_te, feature_names, reports_root, workflow_key, title_prefix
    )

    # Background sample for runtime Linear/Kernel SHAP
    bg_arr = X_tr.copy()
    for step_name, est in best_pipe.steps[:-1]:
        if step_name != "smote" and hasattr(est, "transform"):
            bg_arr = est.transform(bg_arr)
    bg_np = np.asarray(bg_arr, dtype=np.float64)[: min(40, len(X_tr))]

    trained_at = datetime.now(timezone.utc).isoformat()
    feature_baselines = compute_training_feature_baselines(X_tr, feature_names)
    bundle = {
        "workflow_key": workflow_key,
        "pipeline": best_pipe,
        "calibrated_pipeline": calibrated_pipe,
        "feature_names": feature_names,
        "feature_baselines": feature_baselines,
        "model_name": best_name,
        "model_version": model_version,
        "dataset_source": dataset_source,
        "dataset_version": dataset_version,
        "parent_version": parent_version,
        "approval_status": approval_status,
        "approved_by": approved_by,
        "metrics": final_test_metrics,
        "calibration_metrics": final_test_metrics["calibration"],
        "is_calibrated": is_calibrated,
        "trained_at": trained_at,
        "background_transformed": bg_np,
        "notes": notes,
    }

    # Immutable versioned artifact storage + active pointer + held-out independent test set
    ver_dir = out_art_dir / "versions" / model_version
    ver_dir.mkdir(parents=True, exist_ok=True)
    ver_bundle_path = ver_dir / "model_bundle.joblib"
    joblib.dump(bundle, ver_bundle_path)
    (ver_dir / "metadata.json").write_text(
        json.dumps(
            {
                "workflow_key": workflow_key,
                "model_name": best_name,
                "model_version": model_version,
                "dataset_source": dataset_source,
                "dataset_version": dataset_version,
                "parent_version": parent_version,
                "approval_status": approval_status,
                "approved_by": approved_by,
                "metrics": final_test_metrics,
                "calibration_metrics": final_test_metrics["calibration"],
                "is_calibrated": is_calibrated,
                "feature_names": feature_names,
                "feature_baselines": feature_baselines,
                "trained_at": trained_at,
                "notes": notes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    test_split_path = out_art_dir / "independent_test_set.joblib"
    joblib.dump(
        {"X_test": X_te, "y_test": y_te, "groups_test": groups[te_idx], "feature_names": feature_names},
        test_split_path,
    )

    bundle_path = out_art_dir / "model_bundle.joblib"
    if approval_status == "approved_active":
        joblib.dump(bundle, bundle_path)
        (out_art_dir / "active_pointer.json").write_text(
            json.dumps(
                {
                    "active_version": model_version,
                    "updated_at": trained_at,
                    "updated_by": approved_by,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    report_payload = {
        "workflow_key": workflow_key,
        "dataset_source": dataset_source,
        "model_version": model_version,
        "selected_model": best_name,
        "is_calibrated": is_calibrated,
        "participant_counts": {
            "total_participants": int(len(np.unique(groups))),
            "train_participants": int(len(np.unique(groups[tr_idx]))),
            "val_participants": int(len(np.unique(groups[va_idx]))),
            "test_participants": int(len(np.unique(groups[te_idx]))),
            "train_samples": int(len(tr_idx)),
            "val_samples": int(len(va_idx)),
            "test_samples": int(len(te_idx)),
        },
        "eda": eda_stats,
        "model_comparison": comparison,
        "best_test_metrics": final_test_metrics,
        "top_shap_features": shap_top,
        "plots": {
            "eda": eda_stats["eda_plot"],
            "evaluation": str(eval_plot_path),
            "shap": shap_plot_path,
        },
        "artifact_path": str(bundle_path),
        "trained_at": trained_at,
        "notes": notes,
    }
    metrics_json_path = reports_root / f"{workflow_key}_report.json"
    metrics_json_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    print(
        f"[TRAINED] {workflow_key}: best={best_name} | Test Acc={final_test_metrics['accuracy']} "
        f"| F1={final_test_metrics['f1_score']} | ROC-AUC={final_test_metrics['roc_auc']} "
        f"| Calibrated={is_calibrated}"
    )
    return report_payload
