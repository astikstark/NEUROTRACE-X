"""
Train & Evaluate Gait Classification Models (Module C - VGRF Sensor Modality).

Uses PhysioNet Gait in Parkinson's Disease Database (`gaitpdb` v1.0.0, ODC-By v1.0):
93 Parkinson's disease patients and 73 healthy controls (166 unique participants, ~306 walk trials).
Strictly splits by participant ID (`GaPt03`, `GaCo01`, etc.) so no participant's repeated
walks cross between training and test partitions.

Scientific integrity note:
This model is explicitly named `gait_vgrf` because it is trained on 16-sensor vertical
ground reaction force (VGRF) insole data, NOT on 2D monocular camera video pose landmarks.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.feature_extraction.gait_features import extract_vgrf_gait_features
from ml.training.common import run_modality_training_pipeline

ARTIFACTS_DIR = ROOT_DIR / "ml" / "artifacts"
REPORTS_DIR = ROOT_DIR / "ml" / "reports"
DATASETS_DIR = ROOT_DIR / "datasets" / "gait" / "physionet_gaitpdb"


def _parse_gaitpdb_filename(fname: str) -> tuple[str, int] | None:
    """
    PhysioNet gaitpdb naming: <Study><Group><SubjNum>_<Trial>.txt
    e.g. GaPt03_01.txt -> participant='GaPt03', label=1 (Pt = PD)
         JuCo05_01.txt -> participant='JuCo05', label=0 (Co = Control)
    """
    m = re.match(r"^([A-Za-z]{2}(Pt|Co)\d+)_", fname)
    if not m:
        return None
    participant_id = m.group(1)
    label = 1 if m.group(2) == "Pt" else 0
    return participant_id, label


def train_gait_physionet_vgrf() -> dict:
    txt_files = sorted(DATASETS_DIR.rglob("*_*.txt"))
    rows: list[dict[str, float]] = []
    labels: list[int] = []
    groups: list[str] = []

    for fpath in txt_files:
        parsed = _parse_gaitpdb_filename(fpath.name)
        if parsed is None:
            continue
        participant_id, label = parsed
        try:
            arr = np.loadtxt(fpath, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[0] < 300 or arr.shape[1] < 19:
                continue
            feats = extract_vgrf_gait_features(arr, fs=100.0)
            rows.append(feats)
            labels.append(label)
            groups.append(participant_id)
        except Exception as exc:
            print(f"  [WARN] Skipped {fpath.name}: {exc}")

    df = pd.DataFrame(rows)
    feature_names = sorted(df.columns.tolist())
    X = df[feature_names].copy()
    y = np.array(labels, dtype=int)
    grp_arr = np.array(groups)

    print(
        f"\n=== Training Gait VGRF Module C (PhysioNet gaitpdb: {len(df)} walks across "
        f"{len(np.unique(grp_arr))} participants | PD={int(np.sum(y==1))}, HC={int(np.sum(y==0))}) ==="
    )
    return run_modality_training_pipeline(
        workflow_key="gait_vgrf",
        X=X,
        y=y,
        groups=grp_arr,
        feature_names=feature_names,
        dataset_source="PhysioNet Gait in Parkinson's Disease (gaitpdb v1.0.0, ODC-By v1.0)",
        model_version="gait-vgrf-physionet-v1.0",
        artifacts_root=ARTIFACTS_DIR,
        reports_root=REPORTS_DIR,
        title_prefix="Gait VGRF (PhysioNet)",
        notes=(
            "Trained on PhysioNet gaitpdb 100 Hz insole force sensors across 166 unique participants. "
            "Kept strictly separate from 2D monocular pose video feature extraction."
        ),
        random_state=42,
    )


if __name__ == "__main__":
    train_gait_physionet_vgrf()
