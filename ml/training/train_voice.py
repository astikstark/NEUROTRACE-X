"""
Train & Evaluate Voice Classification Models (Module A).

Workflow A: Tabular voice feature models on UCI ID 174 (and benchmark audit on UCI ID 470).
Workflow B: Raw audio (.wav) feature extraction & classification trained on Figshare 23849127 (CC BY 4.0).

Strictly enforces participant-level splitting (no same-subject leakage across train/val/test)
and keeps raw-audio vs tabular-UCI schemas completely separate.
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

from ml.feature_extraction.voice_features import process_voice_file
from ml.training.common import run_modality_training_pipeline

ARTIFACTS_DIR = ROOT_DIR / "ml" / "artifacts"
REPORTS_DIR = ROOT_DIR / "ml" / "reports"
DATASETS_DIR = ROOT_DIR / "datasets" / "voice"


def train_voice_uci_174() -> dict:
    """Workflow A1: UCI Parkinson's Dataset (ID 174, 195 samples / 31 participants)."""
    csv_path = DATASETS_DIR / "uci_174" / "parkinsons.data"
    df = pd.read_csv(csv_path)
    # Extract true participant ID from `name` (e.g., phon_R01_S01_1 -> S01)
    groups = df["name"].astype(str).apply(lambda s: "_".join(s.split("_")[:3])).to_numpy()
    y = df["status"].astype(int).to_numpy()
    feature_names = [c for c in df.columns if c not in {"name", "status"}]
    X = df[feature_names].copy()

    print(f"\n=== Training Voice Tabular Workflow A (UCI ID 174: {len(df)} rows, {len(np.unique(groups))} subjects) ===")
    return run_modality_training_pipeline(
        workflow_key="voice_uci",
        X=X,
        y=y,
        groups=groups,
        feature_names=feature_names,
        dataset_source="UCI Parkinson's Dataset (ID 174, Little et al.)",
        model_version="voice-uci174-v1.0",
        artifacts_root=ARTIFACTS_DIR,
        reports_root=REPORTS_DIR,
        title_prefix="Voice Tabular (UCI 174)",
        notes=(
            "Trained on pre-extracted UCI ID 174 acoustic descriptors with strict participant-level "
            "(subject ID) grouping across train/val/test. Never claim this model was trained on raw audio."
        ),
        random_state=42,
    )


def train_voice_uci_470_benchmark() -> dict:
    """Workflow A2: UCI Parkinson's Classification (ID 470, 756 samples / 252 participants)."""
    csv_path = DATASETS_DIR / "uci_470" / "pd_speech_features.csv"
    df = pd.read_csv(csv_path, header=1)
    groups = df["id"].astype(str).to_numpy()
    y = df["class"].astype(int).to_numpy()
    drop_cols = {"id", "class", "gender"}
    feature_names = [c for c in df.columns if c not in drop_cols]
    X = df[feature_names].copy()

    print(f"\n=== Training Voice Benchmark Workflow A2 (UCI ID 470: {len(df)} rows, {len(np.unique(groups))} subjects) ===")
    return run_modality_training_pipeline(
        workflow_key="voice_uci_470",
        X=X,
        y=y,
        groups=groups,
        feature_names=feature_names,
        dataset_source="UCI Parkinson's Disease Classification (ID 470, Sakar et al. 2019)",
        model_version="voice-uci470-v1.0",
        artifacts_root=ARTIFACTS_DIR,
        reports_root=REPORTS_DIR,
        title_prefix="Voice High-Dim (UCI 470)",
        notes=(
            "Secondary benchmark trained on UCI ID 470 (756 samples across 252 subjects x 3 reps, "
            "grouped strictly by participant ID)."
        ),
        random_state=42,
    )


def _extract_figshare_group_id(filename: str) -> str:
    """Extract speaker/sample stem to prevent duplicate-prefix leakage if multiple files exist."""
    stem = Path(filename).stem
    m = re.match(r"^(AH_[A-Za-z0-9]+)_", stem)
    return m.group(1) if m else stem


def train_voice_raw_wav() -> dict:
    """Workflow B: Genuine raw WAV voice model trained on Figshare CC-BY-4.0 dataset."""
    base = DATASETS_DIR / "figshare_raw_wav"
    pd_wavs = sorted((base / "PD_AH").rglob("*.wav"))
    hc_wavs = sorted((base / "HC_AH").rglob("*.wav"))

    rows: list[dict[str, float]] = []
    labels: list[int] = []
    groups: list[str] = []

    for label, wav_list in [(1, pd_wavs), (0, hc_wavs)]:
        for wav_path in wav_list:
            try:
                art = process_voice_file(wav_path)
                rows.append(art.features)
                labels.append(label)
                groups.append(f"{label}_{_extract_figshare_group_id(wav_path.name)}")
            except Exception as exc:
                print(f"  [WARN] Skipped {wav_path.name}: {exc}")

    df = pd.DataFrame(rows)
    feature_names = sorted(df.columns.tolist())
    X = df[feature_names].copy()
    y = np.array(labels, dtype=int)
    grp_arr = np.array(groups)

    print(
        f"\n=== Training Voice Raw Audio Workflow B (Figshare 23849127: {len(df)} WAVs, "
        f"{int(np.sum(y==1))} PD / {int(np.sum(y==0))} HC, {len(np.unique(grp_arr))} groups) ==="
    )
    return run_modality_training_pipeline(
        workflow_key="voice_raw",
        X=X,
        y=y,
        groups=grp_arr,
        feature_names=feature_names,
        dataset_source="Figshare Raw Voice Corpus (DOI: 10.6084/m9.figshare.23849127, CC BY 4.0)",
        model_version="voice-raw-figshare-v1.0",
        artifacts_root=ARTIFACTS_DIR,
        reports_root=REPORTS_DIR,
        title_prefix="Voice Raw Audio (Figshare)",
        notes=(
            "Trained directly on 16 kHz preprocessed raw .wav recordings using the exact runtime "
            "Praat/Parselmouth + Librosa feature pipeline."
        ),
        random_state=42,
    )


def main() -> None:
    train_voice_uci_174()
    train_voice_uci_470_benchmark()
    train_voice_raw_wav()


if __name__ == "__main__":
    main()
