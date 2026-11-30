"""Unit and model tests for Module C (Gait Video Pose & PhysioNet VGRF)."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import pytest

from ml.feature_extraction.gait_features import (
    GaitProcessingError,
    extract_vgrf_gait_features,
    process_gait_video,
)

ROOT_DIR = Path(__file__).resolve().parents[1]


def _create_synthetic_walking_mp4(path: Path, frames: int = 32, fps: float = 15.0) -> Path:
    """Create a valid MP4 clip with a moving synthetic stick-figure silhouette."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (320, 240))
    assert writer.isOpened()
    for i in range(frames):
        frame = np.full((240, 320, 3), 24, dtype=np.uint8)
        cx = 100 + int(i * 3)
        phase = math.sin(i * 0.45)
        # Head, torso, arms, legs
        cv2.circle(frame, (cx, 60), 14, (220, 220, 220), -1)
        cv2.line(frame, (cx, 74), (cx, 140), (220, 220, 220), 6)
        cv2.line(frame, (cx, 90), (cx + int(18 * phase), 125), (200, 200, 200), 4)
        cv2.line(frame, (cx, 90), (cx - int(18 * phase), 125), (200, 200, 200), 4)
        cv2.line(frame, (cx, 140), (cx + int(22 * phase), 205), (210, 210, 210), 5)
        cv2.line(frame, (cx, 140), (cx - int(22 * phase), 205), (210, 210, 210), 5)
        writer.write(frame)
    writer.release()
    return path


def test_gait_video_decoding_and_pose_pipeline(tmp_path: Path) -> None:
    vid = _create_synthetic_walking_mp4(tmp_path / "walk_test.mp4")
    art = process_gait_video(vid)

    assert art.frames_processed >= 10
    assert art.duration_sec > 1.0
    assert 0.0 <= art.pose_detection_rate <= 1.0
    assert 0.0 <= art.quality_score <= 100.0
    # Must NEVER invent uncalibrated spatial units
    assert "stride_length_meters" not in art.features
    assert "walking_speed_mps" not in art.features
    for k in ("estimated_cadence_steps_per_min", "knee_symmetry_index", "pose_detection_rate"):
        assert k in art.features
        assert math.isfinite(art.features[k])


def test_gait_rejects_corrupted_or_short_video(tmp_path: Path) -> None:
    corrupt = tmp_path / "bad.mp4"
    corrupt.write_bytes(b"CORRUPTED_VIDEO_BYTES")
    with pytest.raises(GaitProcessingError):
        process_gait_video(corrupt)

    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    with pytest.raises(GaitProcessingError):
        process_gait_video(empty)


def test_gait_vgrf_physionet_feature_extraction_and_model() -> None:
    bundle_path = ROOT_DIR / "ml" / "artifacts" / "gait_vgrf" / "model_bundle.joblib"
    assert bundle_path.exists(), "gait_vgrf model artifact must exist after training"
    bundle = joblib.load(bundle_path)

    sample_files = sorted((ROOT_DIR / "datasets" / "gait" / "physionet_gaitpdb").rglob("*_*.txt"))
    assert len(sample_files) > 0
    arr = np.loadtxt(sample_files[0], dtype=np.float64)
    feats = extract_vgrf_gait_features(arr, fs=100.0)
    df = pd.DataFrame([[feats[f] for f in bundle["feature_names"]]], columns=bundle["feature_names"])
    prob = float(bundle["pipeline"].predict_proba(df)[0, 1])
    assert 0.0 <= prob <= 1.0
