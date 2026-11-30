"""
Upgrade existing trained model bundles into immutable versioned artifact storage
with training reference feature baselines (for drift monitoring) and saved
participant-disjoint independent test splits (for controlled retraining comparison).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.feature_extraction.gait_features import extract_vgrf_gait_features
from ml.feature_extraction.handwriting_features import process_handwriting_points
from ml.feature_extraction.voice_features import process_voice_file
from ml.monitoring.drift_monitor import compute_training_feature_baselines
from ml.preprocessing.pipeline_utils import participant_train_val_test_split
from ml.training.train_gait import _parse_gaitpdb_filename
from ml.training.train_handwriting import _parse_uci395_file
from ml.training.train_voice import _extract_figshare_group_id

ARTIFACTS_DIR = ROOT_DIR / "ml" / "artifacts"
DATASETS_DIR = ROOT_DIR / "datasets"

DATASET_VERSIONS = {
    "voice_uci": "uci-174-v1",
    "voice_uci_470": "uci-470-v1",
    "voice_raw": "figshare-23849127-v1",
    "handwriting": "uci-395-v1",
    "gait_vgrf": "physionet-gaitpdb-1.0.0",
}


def _load_xy_groups(workflow_key: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    if workflow_key == "voice_uci":
        df = pd.read_csv(DATASETS_DIR / "voice" / "uci_174" / "parkinsons.data")
        groups = df["name"].astype(str).apply(lambda s: "_".join(s.split("_")[:3])).to_numpy()
        y = df["status"].astype(int).to_numpy()
        cols = [c for c in df.columns if c not in {"name", "status"}]
        return df[cols].copy(), y, groups

    if workflow_key == "voice_uci_470":
        df = pd.read_csv(DATASETS_DIR / "voice" / "uci_470" / "pd_speech_features.csv", header=1)
        groups = df["id"].astype(str).to_numpy()
        y = df["class"].astype(int).to_numpy()
        cols = [c for c in df.columns if c not in {"id", "class", "gender"}]
        return df[cols].copy(), y, groups

    if workflow_key == "voice_raw":
        base = DATASETS_DIR / "voice" / "figshare_raw_wav"
        rows, labels, grps = [], [], []
        for label, folder in [(1, base / "PD_AH"), (0, base / "HC_AH")]:
            for wp in sorted(folder.rglob("*.wav")):
                art = process_voice_file(wp)
                rows.append(art.features)
                labels.append(label)
                grps.append(f"{label}_{_extract_figshare_group_id(wp.name)}")
        df = pd.DataFrame(rows)
        return df[sorted(df.columns)].copy(), np.array(labels, dtype=int), np.array(grps)

    if workflow_key == "handwriting":
        base = DATASETS_DIR / "handwriting" / "uci_395_spiral"
        rows, labels, grps = [], [], []
        for label, folder in [
            (0, base / "hw_dataset" / "control"),
            (1, base / "hw_dataset" / "parkinson"),
            (1, base / "new_dataset" / "parkinson"),
        ]:
            for tp in sorted(folder.glob("*.txt")):
                pid = f"{folder.parent.name}_{tp.stem}"
                try:
                    for seg_tag, pts in _parse_uci395_file(tp):
                        task_type = "circle" if "circle" in seg_tag else "spiral"
                        art = process_handwriting_points(pts, task_type=task_type, canvas_width=500, canvas_height=500)
                        rows.append(art.features)
                        labels.append(label)
                        grps.append(pid)
                except Exception:
                    continue
        df = pd.DataFrame(rows)
        return df[sorted(df.columns)].copy(), np.array(labels, dtype=int), np.array(grps)

    if workflow_key == "gait_vgrf":
        base = DATASETS_DIR / "gait" / "physionet_gaitpdb"
        rows, labels, grps = [], [], []
        for fp in sorted(base.rglob("*_*.txt")):
            parsed = _parse_gaitpdb_filename(fp.name)
            if not parsed:
                continue
            pid, label = parsed
            arr = np.loadtxt(fp, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[0] < 300 or arr.shape[1] < 19:
                continue
            rows.append(extract_vgrf_gait_features(arr, fs=100.0))
            labels.append(label)
            grps.append(pid)
        df = pd.DataFrame(rows)
        return df[sorted(df.columns)].copy(), np.array(labels, dtype=int), np.array(grps)

    raise ValueError(f"Unknown workflow: {workflow_key}")


def migrate_all() -> None:
    for workflow_key, ds_ver in DATASET_VERSIONS.items():
        art_dir = ARTIFACTS_DIR / workflow_key
        bundle_path = art_dir / "model_bundle.joblib"
        if not bundle_path.exists():
            print(f"[SKIP] Missing {bundle_path}")
            continue

        bundle = joblib.load(bundle_path)
        X, y, groups = _load_xy_groups(workflow_key)
        feature_names = list(bundle["feature_names"])
        tr_idx, _va_idx, te_idx = participant_train_val_test_split(X, y, groups, random_state=42)
        X_tr = X.iloc[tr_idx][feature_names]
        X_te = X.iloc[te_idx][feature_names]
        y_te = y[te_idx]

        baselines = compute_training_feature_baselines(X_tr, feature_names)
        model_version = str(bundle["model_version"])

        bundle["dataset_version"] = ds_ver
        bundle["feature_baselines"] = baselines
        bundle["approval_status"] = "approved_active"
        bundle["approved_by"] = "initial_validation_gate"
        bundle["parent_version"] = None

        ver_dir = art_dir / "versions" / model_version
        ver_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, ver_dir / "model_bundle.joblib")
        joblib.dump(bundle, bundle_path)

        (ver_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "workflow_key": workflow_key,
                    "model_name": bundle["model_name"],
                    "model_version": model_version,
                    "dataset_source": bundle["dataset_source"],
                    "dataset_version": ds_ver,
                    "parent_version": None,
                    "approval_status": "approved_active",
                    "approved_by": "initial_validation_gate",
                    "metrics": bundle.get("metrics", {}),
                    "calibration_metrics": bundle.get("calibration_metrics", {}),
                    "is_calibrated": bool(bundle.get("is_calibrated", False)),
                    "feature_names": feature_names,
                    "feature_baselines": baselines,
                    "trained_at": bundle.get("trained_at", ""),
                    "notes": bundle.get("notes", ""),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        (art_dir / "active_pointer.json").write_text(
            json.dumps(
                {
                    "active_version": model_version,
                    "updated_at": bundle.get("trained_at", ""),
                    "updated_by": "initial_validation_gate",
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        joblib.dump(
            {
                "X_test": X_te,
                "y_test": y_te,
                "groups_test": groups[te_idx],
                "feature_names": feature_names,
            },
            art_dir / "independent_test_set.joblib",
        )
        print(
            f"[MIGRATED] {workflow_key} -> version={model_version}, dataset_version={ds_ver}, "
            f"baselines={len(baselines)} features, indep_test={len(y_te)} samples"
        )


if __name__ == "__main__":
    migrate_all()
