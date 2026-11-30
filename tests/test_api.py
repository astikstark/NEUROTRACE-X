"""End-to-End FastAPI Endpoint, Security, Validation & Integration Tests."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app


def _make_test_wav_bytes(duration: float = 2.0, sr: int = 16000) -> bytes:
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
    sig = 0.4 * np.sin(2 * np.pi * 145.0 * t) + 0.15 * np.sin(2 * np.pi * 290.0 * t)
    buf = io.BytesIO()
    sf.write(buf, sig.astype(np.float32), sr, format="WAV")
    return buf.getvalue()


def _make_test_mp4_bytes(tmp_path: Path) -> bytes:
    p = tmp_path / "gait_clip.mp4"
    writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (240, 180))
    for i in range(20):
        frame = np.full((180, 240, 3), 20, dtype=np.uint8)
        cv2.circle(frame, (80 + i * 3, 50), 10, (220, 220, 220), -1)
        cv2.line(frame, (80 + i * 3, 60), (80 + i * 3, 140), (200, 200, 200), 4)
        writer.write(frame)
    writer.release()
    return p.read_bytes()


def test_full_api_workflows_and_security(tmp_path: Path) -> None:
    subj = "QA-TEST-001"
    with TestClient(app) as client:
        # 1. Health & Models Status
        h = client.get("/api/v1/health")
        assert h.status_code == 200
        assert h.json()["database_connected"] is True

        m = client.get("/api/v1/models/status")
        assert m.status_code == 200
        assert len(m.json()["models"]) >= 3

        # 2. Voice Raw Audio Analysis (Journey 1)
        wav_bytes = _make_test_wav_bytes()
        vr = client.post(
            "/api/v1/voice/analyze",
            data={"subject_code": subj, "notes": "qa-voice"},
            files={"file": ("test_vowel.wav", wav_bytes, "audio/wav")},
        )
        assert vr.status_code == 200
        v_json = vr.json()
        assert v_json["workflow_type"] == "raw_audio"
        assert v_json["raw_recording_retained"] is False
        assert v_json["prediction"]["model_status"] == "trained_and_loaded"
        voice_id = v_json["assessment_id"]

        # Verify temp dir cleaned up (no leftover files!)
        temp_dir = Path(settings.TEMP_UPLOAD_DIR)
        if temp_dir.exists():
            assert list(temp_dir.iterdir()) == []

        # 2b. Voice Tabular UCI Workflow A
        tab_feats = {
            "MDVP:Fo(Hz)": 119.992, "MDVP:Fhi(Hz)": 157.302, "MDVP:Flo(Hz)": 74.997,
            "MDVP:Jitter(%)": 0.00784, "MDVP:Jitter(Abs)": 0.00007, "MDVP:RAP": 0.0037,
            "MDVP:PPQ": 0.00554, "Jitter:DDP": 0.01109, "MDVP:Shimmer": 0.04374,
            "MDVP:Shimmer(dB)": 0.426, "Shimmer:APQ3": 0.02182, "Shimmer:APQ5": 0.0313,
            "MDVP:APQ": 0.02971, "Shimmer:DDA": 0.06545, "NHR": 0.02211, "HNR": 21.033,
            "RPDE": 0.414783, "DFA": 0.815285, "spread1": -4.813031,
            "spread2": 0.266482, "D2": 2.301442, "PPE": 0.284654,
        }
        tr = client.post(
            "/api/v1/voice/analyze-tabular",
            json={"subject_code": subj, "features": tab_feats, "notes": "qa-tabular"},
        )
        assert tr.status_code == 200
        assert tr.json()["workflow_type"] == "tabular_uci"

        # 3. Handwriting Analysis (Journey 2)
        pts = []
        for i in range(60):
            theta = (i / 59.0) * 4.0 * np.pi
            r = 8.0 * theta
            pts.append(
                {
                    "x": float(250 + r * np.cos(theta)),
                    "y": float(250 + r * np.sin(theta)),
                    "t": float(i * 25),
                    "event": "down" if i == 0 else ("up" if i == 59 else "move"),
                    "pressure": 0.6,
                }
            )
        hr = client.post(
            "/api/v1/handwriting/analyze",
            json={"subject_code": subj, "task_type": "spiral", "points": pts},
        )
        assert hr.status_code == 200
        hw_json = hr.json()
        assert hw_json["prediction"]["model_status"] == "trained_and_loaded"
        assert hw_json["processed_preview_b64"]
        hw_id = hw_json["assessment_id"]

        # 4. Gait Video Analysis (Journey 3)
        mp4_bytes = _make_test_mp4_bytes(tmp_path)
        gr = client.post(
            "/api/v1/gait/analyze",
            data={"subject_code": subj},
            files={"file": ("walk.mp4", mp4_bytes, "video/mp4")},
        )
        assert gr.status_code == 200
        g_json = gr.json()
        assert g_json["source_type"] == "video_pose"
        assert g_json["prediction"]["model_status"] == "feature_extraction_only"
        assert "stride_length_meters" not in g_json["extracted_features"]
        gait_id = g_json["assessment_id"]

        # 5. Multimodal Fusion (Journey 4 - must withhold combined score honestly)
        fr = client.post(
            "/api/v1/fusion/analyze",
            json={
                "subject_code": subj,
                "voice_assessment_id": voice_id,
                "handwriting_assessment_id": hw_id,
                "gait_assessment_id": gait_id,
            },
        )
        assert fr.status_code == 200
        f_json = fr.json()
        assert f_json["fusion_status"] == "unavailable"
        assert f_json["combined_score"] is None
        assert set(f_json["modalities_evaluated"]) == {"voice", "handwriting", "gait"}
        fusion_id = f_json["assessment_id"]

        # 6. PDF & JSON Export (Journey 5)
        pdf_res = client.get(f"/api/v1/assessments/{fusion_id}/report")
        assert pdf_res.status_code == 200
        assert pdf_res.headers["content-type"] == "application/pdf"
        assert pdf_res.content[:4] == b"%PDF"

        exp_res = client.get(f"/api/v1/assessments/{fusion_id}/export")
        assert exp_res.status_code == 200

        # 7. Dashboard, History & Consent
        dash = client.get(f"/api/v1/dashboard/summary?subject_code={subj}")
        assert dash.status_code == 200
        assert dash.json()["total_assessments"] == 5

        hist = client.get(f"/api/v1/assessments?subject_code={subj}")
        assert hist.status_code == 200
        assert hist.json()["total"] == 5

        cons = client.post(
            "/api/v1/consent",
            json={
                "subject_code": subj,
                "display_name": "QA Test",
                "accepted": True,
                "retain_raw_recordings": False,
                "dpdp_notice_acknowledged": True,
            },
        )
        assert cons.status_code == 200

        # 8. Security & Negative Input Tests
        # Path traversal filename
        bad_name = client.post(
            "/api/v1/voice/analyze",
            data={"subject_code": subj},
            files={"file": ("../../etc/passwd.wav", wav_bytes, "audio/wav")},
        )
        assert bad_name.status_code == 400

        # Invalid extension
        bad_ext = client.post(
            "/api/v1/voice/analyze",
            data={"subject_code": subj},
            files={"file": ("script.exe", b"MZ", "application/octet-stream")},
        )
        assert bad_ext.status_code == 415

        # Empty file
        empty_up = client.post(
            "/api/v1/voice/analyze",
            data={"subject_code": subj},
            files={"file": ("empty.wav", b"", "audio/wav")},
        )
        assert empty_up.status_code == 400

        # Oversized file (> MAX_UPLOAD_MB)
        orig_mb = settings.MAX_UPLOAD_MB
        settings.MAX_UPLOAD_MB = 1
        try:
            oversized = client.post(
                "/api/v1/voice/analyze",
                data={"subject_code": subj},
                files={"file": ("huge.wav", b"0" * (1024 * 1024 + 128), "audio/wav")},
            )
            assert oversized.status_code == 413
        finally:
            settings.MAX_UPLOAD_MB = orig_mb

        # Corrupted audio
        bad_audio = client.post(
            "/api/v1/voice/analyze",
            data={"subject_code": subj},
            files={"file": ("corrupt.wav", b"INVALID_WAV_DATA_1234", "audio/wav")},
        )
        assert bad_audio.status_code == 422

        # Missing assessment 404
        assert client.get("/api/v1/assessments/nonexistent-id").status_code == 404

        # Invalid subject code (traversal attempt)
        bad_subj = client.post(
            "/api/v1/handwriting/analyze",
            json={"subject_code": "../admin", "task_type": "spiral", "points": pts},
        )
        assert bad_subj.status_code == 422

        # 9. Delete single assessment & Full DPDP Erasure
        del_one = client.delete(f"/api/v1/assessments/{gait_id}")
        assert del_one.status_code == 200
        assert client.get(f"/api/v1/assessments/{gait_id}").status_code == 404

        erase = client.delete(f"/api/v1/users/{subj}/data")
        assert erase.status_code == 200
        assert erase.json()["erased"] is True
        assert client.get(f"/api/v1/assessments?subject_code={subj}").json()["total"] == 0
