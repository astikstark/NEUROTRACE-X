"""Measure real runtime performance benchmarks for NEUROTRACE X components."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT_DIR / "backend"
for p in (str(BACKEND_DIR), str(ROOT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from fastapi.testclient import TestClient
from app.main import app
from app.services.model_service import ModelManager
from ml.feature_extraction.gait_features import process_gait_video
from ml.feature_extraction.handwriting_features import process_handwriting_points
from ml.feature_extraction.voice_features import process_voice_file


def main() -> None:
    timings: dict[str, float] = {}

    # 1. Model Loading Time
    t0 = time.perf_counter()
    mm = ModelManager()
    timings["model_loading_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # 2. Voice Audio Processing Time (using real Figshare WAV)
    wav_sample = sorted((ROOT_DIR / "datasets" / "voice" / "figshare_raw_wav" / "PD_AH").rglob("*.wav"))[0]
    t0 = time.perf_counter()
    _ = process_voice_file(wav_sample)
    timings["audio_processing_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # 3. Handwriting Image + Kinematic Processing Time
    pts = [
        {
            "x": float(250 + 8 * (i / 10) * np.cos(i / 10)),
            "y": float(250 + 8 * (i / 10) * np.sin(i / 10)),
            "t": float(i * 20),
            "event": "down" if i == 0 else ("up" if i == 119 else "move"),
            "pressure": 0.6,
        }
        for i in range(120)
    ]
    t0 = time.perf_counter()
    _ = process_handwriting_points(pts, task_type="spiral")
    timings["handwriting_processing_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # 4. Gait Video Processing Time (synthetic 30-frame MP4)
    tmp_mp4 = ROOT_DIR / "ml" / "reports" / "_perf_tmp.mp4"
    writer = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (320, 240))
    for i in range(30):
        f = np.full((240, 320, 3), 24, dtype=np.uint8)
        cv2.circle(f, (100 + i * 3, 60), 12, (220, 220, 220), -1)
        cv2.line(f, (100 + i * 3, 72), (100 + i * 3, 180), (200, 200, 200), 5)
        writer.write(f)
    writer.release()

    t0 = time.perf_counter()
    _ = process_gait_video(tmp_mp4)
    timings["gait_video_processing_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    tmp_mp4.unlink(missing_ok=True)

    # 5. Backend Startup + API + DB Query Time
    t0 = time.perf_counter()
    with TestClient(app) as client:
        timings["backend_startup_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        t1 = time.perf_counter()
        client.get("/api/v1/health")
        timings["api_health_ms"] = round((time.perf_counter() - t1) * 1000.0, 2)

        t2 = time.perf_counter()
        client.get("/api/v1/dashboard/summary")
        timings["api_dashboard_db_ms"] = round((time.perf_counter() - t2) * 1000.0, 2)

    out_path = ROOT_DIR / "ml" / "reports" / "performance_benchmarks.json"
    out_path.write_text(json.dumps(timings, indent=2), encoding="utf-8")
    print("Performance Benchmarks (ms):", json.dumps(timings, indent=2))


if __name__ == "__main__":
    main()
