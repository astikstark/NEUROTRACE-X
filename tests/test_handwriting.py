"""Unit and model tests for Module B (Handwriting, OpenCV & Tremor FFT)."""

from __future__ import annotations

import base64
import math
from pathlib import Path

import joblib
import pandas as pd
import pytest

from ml.feature_extraction.handwriting_features import (
    HandwritingProcessingError,
    process_handwriting_points,
)

ROOT_DIR = Path(__file__).resolve().parents[1]


def _make_spiral_points(n: int = 180, tremor_amp: float = 2.0) -> list[dict]:
    pts = []
    cx, cy = 250.0, 250.0
    for i in range(n):
        frac = i / (n - 1)
        theta = frac * 6.0 * math.pi
        r = 9.0 * theta + tremor_amp * math.sin(2.0 * math.pi * 5.0 * (i * 0.02))
        pts.append(
            {
                "x": cx + r * math.cos(theta),
                "y": cy + r * math.sin(theta),
                "t": i * 20.0,
                "event": "down" if i == 0 else ("up" if i == n - 1 else "move"),
                "pressure": 0.65,
            }
        )
    return pts


@pytest.mark.parametrize("task_type", ["spiral", "line", "circle", "freehand"])
def test_handwriting_all_task_types_and_opencv_preview(task_type: str) -> None:
    pts = _make_spiral_points()
    art = process_handwriting_points(pts, task_type=task_type, canvas_width=500, canvas_height=500)

    assert art.point_count == len(pts)
    assert art.stroke_count == 1
    assert art.duration_sec > 3.0
    assert 0.0 <= art.quality_score <= 100.0
    assert len(art.processed_preview_b64) > 200
    raw_png = base64.b64decode(art.processed_preview_b64)
    assert raw_png[:4] == b"\x89PNG"

    for key in (
        "spiral_regularity",
        "line_deviation_px",
        "drawing_speed_mean_px_s",
        "tremor_power_3_7hz",
        "tremor_power_7_12hz",
        "img_solidity",
        "path_smoothness",
    ):
        assert key in art.features
        assert math.isfinite(art.features[key])


def test_handwriting_rejects_degenerate_inputs() -> None:
    with pytest.raises(HandwritingProcessingError):
        process_handwriting_points([{"x": 10, "y": 10, "t": 0, "event": "down"}] * 3)

    # Zero-length stationary taps
    stationary = [{"x": 100.0, "y": 100.0, "t": float(i * 10), "event": "move"} for i in range(12)]
    with pytest.raises(HandwritingProcessingError):
        process_handwriting_points(stationary)


def test_handwriting_model_reloads_and_predicts() -> None:
    bundle_path = ROOT_DIR / "ml" / "artifacts" / "handwriting" / "model_bundle.joblib"
    assert bundle_path.exists(), "handwriting model artifact must exist after training"
    bundle = joblib.load(bundle_path)
    art = process_handwriting_points(_make_spiral_points(tremor_amp=4.5), task_type="spiral")
    df = pd.DataFrame([[art.features[f] for f in bundle["feature_names"]]], columns=bundle["feature_names"])
    prob = float(bundle["pipeline"].predict_proba(df)[0, 1])
    assert 0.0 <= prob <= 1.0
