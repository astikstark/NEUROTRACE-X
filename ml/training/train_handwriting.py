"""
Train & Evaluate Handwriting Spiral / Tremor Classification Models (Module B).

Uses UCI Parkinson Disease Spiral Drawings Using Digitized Graphics Tablet (ID 395, CC BY 4.0).
Feeds genuine digitized tablet trajectories (X, Y, Timestamp, Test ID) through the exact runtime
OpenCV + kinematic + FFT tremor feature extractor (`process_handwriting_points`), ensuring
zero training-serving skew and strict participant-level train/val/test separation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.feature_extraction.handwriting_features import process_handwriting_points
from ml.training.common import run_modality_training_pipeline

ARTIFACTS_DIR = ROOT_DIR / "ml" / "artifacts"
REPORTS_DIR = ROOT_DIR / "ml" / "reports"
DATASETS_DIR = ROOT_DIR / "datasets" / "handwriting" / "uci_395_spiral"

TEST_ID_MAP = {0: "spiral", 1: "spiral", 2: "circle"}


def _parse_uci395_file(txt_path: Path) -> list[tuple[str, list[dict]]]:
    """
    Parse semicolon-delimited UCI 395 recording:
    X ; Y ; Z ; Pressure ; GripAngle ; Timestamp ; Test ID
    Groups segments by Test ID (0=Static Spiral, 1=Dynamic Spiral, 2=Circular Motion)
    and converts tablet coordinates into canonical 500x500 canvas space + relative ms timestamps.
    """
    raw_rows: list[list[float]] = []
    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = [p.strip() for p in line.strip().split(";")]
            if len(parts) < 7:
                continue
            try:
                vals = [float(p) for p in parts[:7]]
                raw_rows.append(vals)
            except ValueError:
                continue

    if not raw_rows:
        return []

    arr = np.asarray(raw_rows, dtype=np.float64)
    # Only keep pen-on-surface or low-hover points (Z == 0 or Pressure > 0) when available
    on_surface = arr[(arr[:, 3] > 0) | (arr[:, 2] == 0)]
    if len(on_surface) >= 15:
        arr = on_surface

    # Scale X, Y smoothly into 500x500 canvas
    min_x, max_x = float(np.min(arr[:, 0])), float(np.max(arr[:, 0]))
    min_y, max_y = float(np.min(arr[:, 1])), float(np.max(arr[:, 1]))
    span = max(max_x - min_x, max_y - min_y, 1.0)

    segments: list[tuple[str, list[dict]]] = []
    for test_id in np.unique(arr[:, 6]):
        sub = arr[arr[:, 6] == test_id]
        if len(sub) < 15:
            continue
        t0 = float(sub[0, 5])
        task_name = TEST_ID_MAP.get(int(test_id), "spiral")
        pts: list[dict] = []
        for idx, row in enumerate(sub):
            nx = 40.0 + ((float(row[0]) - min_x) / span) * 420.0
            ny = 40.0 + ((float(row[1]) - min_y) / span) * 420.0
            t_ms = max(0.0, float(row[5] - t0))
            ev = "down" if idx == 0 else ("up" if idx == len(sub) - 1 else "move")
            pts.append(
                {
                    "x": nx,
                    "y": ny,
                    "t": t_ms,
                    "event": ev,
                    "pressure": float(np.clip(row[3] / 1024.0, 0.0, 1.0)),
                }
            )
        segments.append((f"{int(test_id)}_{task_name}", pts))
    return segments


def train_handwriting_uci395() -> dict:
    folders = [
        (0, DATASETS_DIR / "hw_dataset" / "control"),
        (1, DATASETS_DIR / "hw_dataset" / "parkinson"),
        (1, DATASETS_DIR / "new_dataset" / "parkinson"),
    ]

    rows: list[dict[str, float]] = []
    labels: list[int] = []
    groups: list[str] = []

    for label, folder in folders:
        if not folder.exists():
            continue
        for txt_path in sorted(folder.glob("*.txt")):
            participant_id = f"{folder.parent.name}_{txt_path.stem}"
            try:
                segments = _parse_uci395_file(txt_path)
                for _seg_tag, pts in segments:
                    task_type = "circle" if "circle" in _seg_tag else "spiral"
                    art = process_handwriting_points(
                        pts, task_type=task_type, canvas_width=500, canvas_height=500
                    )
                    rows.append(art.features)
                    labels.append(label)
                    groups.append(participant_id)
            except Exception as exc:
                print(f"  [WARN] Skipped {txt_path.name}: {exc}")

    df = pd.DataFrame(rows)
    feature_names = sorted(df.columns.tolist())
    X = df[feature_names].copy()
    y = np.array(labels, dtype=int)
    grp_arr = np.array(groups)

    print(
        f"\n=== Training Handwriting Module B (UCI ID 395: {len(df)} tasks across "
        f"{len(np.unique(grp_arr))} participants | PD={int(np.sum(y==1))}, HC={int(np.sum(y==0))}) ==="
    )
    return run_modality_training_pipeline(
        workflow_key="handwriting",
        X=X,
        y=y,
        groups=grp_arr,
        feature_names=feature_names,
        dataset_source="UCI Parkinson Disease Spiral Drawings (ID 395, Isenkul et al., CC BY 4.0)",
        model_version="handwriting-uci395-v1.0",
        artifacts_root=ARTIFACTS_DIR,
        reports_root=REPORTS_DIR,
        title_prefix="Handwriting Spiral (UCI 395)",
        notes=(
            "Trained on UCI ID 395 digitized tablet trajectories using the exact runtime OpenCV + "
            "kinematic + FFT tremor extractor, with participant-disjoint splitting across all 77 subjects."
        ),
        random_state=42,
    )


if __name__ == "__main__":
    train_handwriting_uci395()
