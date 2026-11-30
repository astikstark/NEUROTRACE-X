"""
Gait and Body-Movement Video Pose & Sensor Feature Extraction (Module C).

Implements:
1. Multi-format video decoding (MP4, MOV, AVI, MKV, WEBM) via OpenCV + PyAV fallback
2. MediaPipe PoseLandmarker (Tasks Vision API) 33-point full-body skeleton tracking
3. Biomechanical kinematic feature extraction:
   - Hip, knee, ankle, shoulder ranges of motion & variability
   - Left-right symmetry indices
   - Step frequency & cadence estimates via FFT of ankle oscillations
   - Movement smoothness (dimensionless jerk) & harmonic ratio
4. Skeleton visualization overlay frame (base64 PNG) & movement timeline series
5. Explicit scientific safeguard: NEVER estimates absolute stride length (meters) or
   walking speed (m/s) from uncalibrated monocular 2D video.
6. Separate VGRF time-series feature extraction for PhysioNet gaitpdb training/testing.
"""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from scipy.signal import find_peaks

ROOT_DIR = Path(__file__).resolve().parents[2]
POSE_MODEL_PATH = ROOT_DIR / "ml" / "artifacts" / "mediapipe" / "pose_landmarker_lite.task"

# MediaPipe Pose indices
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28
L_HEEL, R_HEEL = 29, 30
L_FOOT, R_FOOT = 31, 32

SKELETON_EDGES = [
    (L_SHOULDER, R_SHOULDER),
    (L_SHOULDER, L_ELBOW),
    (L_ELBOW, L_WRIST),
    (R_SHOULDER, R_ELBOW),
    (R_ELBOW, R_WRIST),
    (L_SHOULDER, L_HIP),
    (R_SHOULDER, R_HIP),
    (L_HIP, R_HIP),
    (L_HIP, L_KNEE),
    (L_KNEE, L_ANKLE),
    (L_ANKLE, L_HEEL),
    (L_ANKLE, L_FOOT),
    (R_HIP, R_KNEE),
    (R_KNEE, R_ANKLE),
    (R_ANKLE, R_HEEL),
    (R_ANKLE, R_FOOT),
]


class GaitProcessingError(ValueError):
    """Raised when a gait video is corrupted, unreadable, or lacks pose frames."""


@dataclass
class GaitAnalysisArtifacts:
    duration_sec: float
    fps: float
    frames_processed: int
    pose_detection_rate: float
    quality_score: float
    quality_status: str
    warnings: list[str]
    features: dict[str, float]
    timeline: list[dict[str, float | None]]
    skeleton_preview_b64: str


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def _joint_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Compute interior 2D angle ABC in degrees."""
    ba = a - b
    bc = c - b
    norm_ba = float(np.linalg.norm(ba))
    norm_bc = float(np.linalg.norm(bc))
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return 180.0
    cos_val = float(np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_val)))


def _decode_video_frames(
    video_path: Path, max_frames: int = 360, target_sample_fps: float = 15.0
) -> tuple[list[np.ndarray], float, float]:
    """
    Decode RGB frames from video file using OpenCV with PyAV fallback.
    Subsamples long videos cleanly up to max_frames while retaining accurate effective FPS.
    Returns (rgb_frames, effective_fps, orig_duration_sec).
    """
    if not video_path.exists() or video_path.stat().st_size == 0:
        raise GaitProcessingError("Video file is missing or empty.")

    frames: list[np.ndarray] = []
    src_fps = 0.0
    duration_sec = 0.0

    # Attempt 1: OpenCV VideoCapture
    cap = cv2.VideoCapture(str(video_path))
    if cap.isOpened():
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if src_fps <= 1.0 or src_fps > 240.0:
            src_fps = 30.0
        total_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        stride = max(1, int(round(src_fps / target_sample_fps)))
        if total_est > 0 and (total_est // stride) > max_frames:
            stride = max(stride, total_est // max_frames)

        idx = 0
        while len(frames) < max_frames:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            if idx % stride == 0:
                h, w = bgr.shape[:2]
                if w > 640:
                    scale = 640.0 / w
                    bgr = cv2.resize(bgr, (640, max(1, int(round(h * scale)))))
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            idx += 1
        cap.release()
        duration_sec = float(idx / src_fps) if idx > 0 else 0.0
        eff_fps = float(len(frames) / duration_sec) if duration_sec > 0 else target_sample_fps
        if frames:
            return frames, eff_fps, duration_sec

    # Attempt 2: PyAV container decode
    try:
        with av.open(str(video_path)) as container:
            v_streams = [s for s in container.streams if s.type == "video"]
            if not v_streams:
                raise GaitProcessingError("No video stream found in uploaded file.")
            stream = v_streams[0]
            avg_rate = float(stream.average_rate) if stream.average_rate else 30.0
            stride = max(1, int(round(avg_rate / target_sample_fps)))
            idx = 0
            for frame in container.decode(stream):
                if idx % stride == 0:
                    rgb = frame.to_ndarray(format="rgb24")
                    h, w = rgb.shape[:2]
                    if w > 640:
                        scale = 640.0 / w
                        rgb = cv2.resize(rgb, (640, max(1, int(round(h * scale)))))
                    frames.append(rgb)
                    if len(frames) >= max_frames:
                        break
                idx += 1
            duration_sec = float(idx / max(avg_rate, 1.0))
            eff_fps = float(len(frames) / duration_sec) if duration_sec > 0 else target_sample_fps
    except GaitProcessingError:
        raise
    except Exception as exc:
        raise GaitProcessingError(f"Failed to decode video file: {exc}") from exc

    if not frames:
        raise GaitProcessingError("Decoded video contained 0 readable frames.")
    return frames, eff_fps, duration_sec


def _draw_pose_overlay(rgb_frame: np.ndarray, landmarks: list[Any]) -> str:
    """Draw cyan/electric-blue MediaPipe pose skeleton on frame and return base64 PNG."""
    bgr = cv2.cvtColor(rgb_frame.copy(), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    # Darken slightly to highlight skeleton
    bgr = (bgr * 0.72).astype(np.uint8)

    pts = [(int(lm.x * w), int(lm.y * h), float(getattr(lm, "visibility", 1.0))) for lm in landmarks]
    for i, j in SKELETON_EDGES:
        if i < len(pts) and j < len(pts) and pts[i][2] > 0.25 and pts[j][2] > 0.25:
            cv2.line(bgr, (pts[i][0], pts[i][1]), (pts[j][0], pts[j][1]), (245, 215, 50), 2, lineType=cv2.LINE_AA)
    for idx in (
        L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST,
        L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE,
    ):
        if idx < len(pts) and pts[idx][2] > 0.25:
            cv2.circle(bgr, (pts[idx][0], pts[idx][1]), 4, (255, 130, 40), -1, lineType=cv2.LINE_AA)
            cv2.circle(bgr, (pts[idx][0], pts[idx][1]), 5, (255, 240, 180), 1, lineType=cv2.LINE_AA)

    ok, buf = cv2.imencode(".png", bgr)
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def process_gait_video(file_path: str | Path) -> GaitAnalysisArtifacts:
    """
    Decode walking video, execute MediaPipe PoseLandmarker across frames,
    and extract kinematic gait biomarkers without uncalibrated spatial claims.
    """
    path = Path(file_path)
    frames, eff_fps, duration_sec = _decode_video_frames(path)
    if len(frames) < 5 or duration_sec < 0.4:
        raise GaitProcessingError(
            f"Video too short ({duration_sec:.2f}s, {len(frames)} sampled frames). Minimum 0.5s walking clip required."
        )

    if not POSE_MODEL_PATH.exists():
        raise GaitProcessingError("MediaPipe pose_landmarker_lite.task model asset is missing.")

    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(POSE_MODEL_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.35,
        min_pose_presence_confidence=0.35,
    )

    timeline: list[dict[str, float | None]] = []
    l_knees: list[float] = []
    r_knees: list[float] = []
    l_hips: list[float] = []
    r_hips: list[float] = []
    l_ankles_y: list[float] = []
    r_ankles_y: list[float] = []
    hip_sways: list[float] = []
    shoulder_tilts: list[float] = []
    l_wrist_amps: list[float] = []
    r_wrist_amps: list[float] = []

    detected_count = 0
    best_preview_b64 = ""
    best_vis_score = -1.0

    with vision.PoseLandmarker.create_from_options(opts) as landmarker:
        for idx, rgb in enumerate(frames):
            t_sec = round(idx / max(eff_fps, 1.0), 3)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect(mp_img)
            if not res.pose_landmarks:
                timeline.append(
                    {
                        "time_sec": t_sec,
                        "left_knee_angle_deg": None,
                        "right_knee_angle_deg": None,
                        "left_ankle_y": None,
                        "right_ankle_y": None,
                        "hip_sway_x": None,
                        "shoulder_tilt_deg": None,
                    }
                )
                continue

            detected_count += 1
            lms = res.pose_landmarks[0]

            def xy(k: int) -> np.ndarray:
                return np.array([lms[k].x, lms[k].y], dtype=np.float64)

            l_knee_ang = _joint_angle_deg(xy(L_HIP), xy(L_KNEE), xy(L_ANKLE))
            r_knee_ang = _joint_angle_deg(xy(R_HIP), xy(R_KNEE), xy(R_ANKLE))
            l_hip_ang = _joint_angle_deg(xy(L_SHOULDER), xy(L_HIP), xy(L_KNEE))
            r_hip_ang = _joint_angle_deg(xy(R_SHOULDER), xy(R_HIP), xy(R_KNEE))

            hip_mid_x = float(0.5 * (lms[L_HIP].x + lms[R_HIP].x))
            sh_dy = float(lms[L_SHOULDER].y - lms[R_SHOULDER].y)
            sh_dx = float(lms[L_SHOULDER].x - lms[R_SHOULDER].x)
            sh_tilt = float(np.degrees(np.arctan2(sh_dy, abs(sh_dx) + 1e-6)))

            l_ankle_y = float(lms[L_ANKLE].y)
            r_ankle_y = float(lms[R_ANKLE].y)
            l_wrist_x = float(lms[L_WRIST].x - lms[L_HIP].x)
            r_wrist_x = float(lms[R_WRIST].x - lms[R_HIP].x)

            l_knees.append(l_knee_ang)
            r_knees.append(r_knee_ang)
            l_hips.append(l_hip_ang)
            r_hips.append(r_hip_ang)
            l_ankles_y.append(l_ankle_y)
            r_ankles_y.append(r_ankle_y)
            hip_sways.append(hip_mid_x)
            shoulder_tilts.append(sh_tilt)
            l_wrist_amps.append(l_wrist_x)
            r_wrist_amps.append(r_wrist_x)

            timeline.append(
                {
                    "time_sec": t_sec,
                    "left_knee_angle_deg": round(l_knee_ang, 2),
                    "right_knee_angle_deg": round(r_knee_ang, 2),
                    "left_ankle_y": round(l_ankle_y, 4),
                    "right_ankle_y": round(r_ankle_y, 4),
                    "hip_sway_x": round(hip_mid_x, 4),
                    "shoulder_tilt_deg": round(sh_tilt, 2),
                }
            )

            mean_vis = float(np.mean([getattr(lms[k], "visibility", 1.0) for k in (L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE)]))
            if mean_vis > best_vis_score:
                best_vis_score = mean_vis
                best_preview_b64 = _draw_pose_overlay(rgb, lms)

    detection_rate = float(detected_count / max(len(frames), 1))
    warnings: list[str] = []
    if detected_count < 4:
        warnings.append(
            "Pose landmarks detected in fewer than 4 frames; ensure full body is visible with clear contrast."
        )
    if detection_rate < 0.50:
        warnings.append(f"Low pose tracking rate ({detection_rate * 100:.1f}%). Camera angle or occlusion may reduce precision.")
    if duration_sec < 2.5:
        warnings.append("Short walking clip (<2.5s); cadence and step-interval variability have higher uncertainty.")

    if detected_count >= 4:
        lk = np.array(l_knees)
        rk = np.array(r_knees)
        lh = np.array(l_hips)
        rh = np.array(r_hips)
        la = np.array(l_ankles_y)
        ra = np.array(r_ankles_y)
        hs = np.array(hip_sways)
        st = np.array(shoulder_tilts)
        lw = np.array(l_wrist_amps)
        rw = np.array(r_wrist_amps)

        l_knee_rom = float(np.ptp(lk))
        r_knee_rom = float(np.ptp(rk))
        l_hip_rom = float(np.ptp(lh))
        r_hip_rom = float(np.ptp(rh))
        l_ankle_amp = float(np.std(la))
        r_ankle_amp = float(np.std(ra))
        l_arm_amp = float(np.std(lw))
        r_arm_amp = float(np.std(rw))

        knee_sym = 1.0 - abs(l_knee_rom - r_knee_rom) / max(l_knee_rom + r_knee_rom, 1e-6)
        ankle_sym = 1.0 - abs(l_ankle_amp - r_ankle_amp) / max(l_ankle_amp + r_ankle_amp, 1e-6)
        arm_asym = abs(l_arm_amp - r_arm_amp) / max(l_arm_amp + r_arm_amp, 1e-6)

        # FFT cadence & step frequency on differential ankle vertical displacement (la - ra)
        ankle_diff = (la - ra) - np.mean(la - ra)
        if len(ankle_diff) >= 8:
            win = np.hanning(len(ankle_diff))
            fft_vals = np.fft.rfft(ankle_diff * win)
            freqs = np.fft.rfftfreq(len(ankle_diff), d=1.0 / max(eff_fps, 1.0))
            power = np.abs(fft_vals) ** 2
            gait_band = (freqs >= 0.4) & (freqs <= 3.5)
            if np.any(gait_band):
                band_f = freqs[gait_band]
                band_p = power[gait_band]
                stride_freq = float(band_f[np.argmax(band_p)])
                # A full gait cycle (L->R->L) corresponds to ~2 steps
                step_freq = stride_freq * 2.0
                cadence = step_freq * 60.0
                harm_ratio = float(np.max(band_p) / max(float(np.sum(band_p)), 1e-9))
            else:
                step_freq, cadence, harm_ratio = 0.0, 0.0, 0.0

            peaks, _ = find_peaks(np.abs(ankle_diff), distance=max(2, int(eff_fps * 0.25)))
            if len(peaks) >= 3:
                intervals = np.diff(peaks) / max(eff_fps, 1.0)
                step_cv = float(np.std(intervals) / max(float(np.mean(intervals)), 1e-6))
            else:
                step_cv = 0.0
        else:
            step_freq, cadence, harm_ratio, step_cv = 0.0, 0.0, 0.0, 0.0

        # Smoothness from knee angle jerk
        knee_vel = np.diff(lk) * eff_fps
        knee_acc = np.diff(knee_vel) * eff_fps if len(knee_vel) > 1 else np.array([0.0])
        knee_jerk = np.diff(knee_acc) * eff_fps if len(knee_acc) > 1 else np.array([0.0])
        smoothness = float(1.0 / (1.0 + math.log1p(float(np.sqrt(np.mean(knee_jerk**2))))))

        features = {
            "left_hip_rom_deg": _safe_float(l_hip_rom),
            "right_hip_rom_deg": _safe_float(r_hip_rom),
            "hip_sway_std_norm": _safe_float(np.std(hs)),
            "left_knee_rom_deg": _safe_float(l_knee_rom),
            "right_knee_rom_deg": _safe_float(r_knee_rom),
            "knee_angle_mean_deg": _safe_float(0.5 * (np.mean(lk) + np.mean(rk))),
            "joint_angle_variation_deg": _safe_float(0.5 * (np.std(lk) + np.std(rk))),
            "left_ankle_vertical_amp": _safe_float(l_ankle_amp),
            "right_ankle_vertical_amp": _safe_float(r_ankle_amp),
            "shoulder_tilt_std_deg": _safe_float(np.std(st)),
            "arm_swing_asymmetry": _safe_float(arm_asym),
            "knee_symmetry_index": _safe_float(np.clip(knee_sym, 0.0, 1.0)),
            "ankle_symmetry_index": _safe_float(np.clip(ankle_sym, 0.0, 1.0)),
            "dominant_step_freq_hz": _safe_float(step_freq),
            "estimated_cadence_steps_per_min": _safe_float(cadence),
            "step_interval_cv": _safe_float(step_cv),
            "jerk_smoothness_index": _safe_float(smoothness),
            "harmonic_ratio": _safe_float(harm_ratio),
            "pose_detection_rate": _safe_float(detection_rate),
            "duration_sec": _safe_float(duration_sec),
        }
    else:
        features = {
            "left_hip_rom_deg": 0.0,
            "right_hip_rom_deg": 0.0,
            "hip_sway_std_norm": 0.0,
            "left_knee_rom_deg": 0.0,
            "right_knee_rom_deg": 0.0,
            "knee_angle_mean_deg": 0.0,
            "joint_angle_variation_deg": 0.0,
            "left_ankle_vertical_amp": 0.0,
            "right_ankle_vertical_amp": 0.0,
            "shoulder_tilt_std_deg": 0.0,
            "arm_swing_asymmetry": 0.0,
            "knee_symmetry_index": 0.0,
            "ankle_symmetry_index": 0.0,
            "dominant_step_freq_hz": 0.0,
            "estimated_cadence_steps_per_min": 0.0,
            "step_interval_cv": 0.0,
            "jerk_smoothness_index": 0.0,
            "harmonic_ratio": 0.0,
            "pose_detection_rate": _safe_float(detection_rate),
            "duration_sec": _safe_float(duration_sec),
        }
        # Fallback preview frame without landmarks if detection failed
        ok, buf = cv2.imencode(".png", cv2.cvtColor(frames[0], cv2.COLOR_RGB2BGR))
        best_preview_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""

    q = 100.0
    if detection_rate < 0.85:
        q -= (0.85 - detection_rate) * 70.0
    if duration_sec < 2.5:
        q -= (2.5 - duration_sec) * 10.0
    if detected_count < 4:
        q = min(q, 20.0)
    quality_score = float(np.clip(q, 5.0, 100.0))
    quality_status = "good" if quality_score >= 75 else ("fair" if quality_score >= 50 else "poor")

    return GaitAnalysisArtifacts(
        duration_sec=duration_sec,
        fps=eff_fps,
        frames_processed=len(frames),
        pose_detection_rate=detection_rate,
        quality_score=quality_score,
        quality_status=quality_status,
        warnings=warnings,
        features=features,
        timeline=timeline[:150],
        skeleton_preview_b64=best_preview_b64,
    )


def extract_vgrf_gait_features(data: np.ndarray, fs: float = 100.0) -> dict[str, float]:
    """
    Extract kinematic/kinetic gait features from PhysioNet gaitpdb 19-column VGRF recordings.
    Columns: [0]=Time, [1..8]=Left foot sensors (N), [9..16]=Right foot sensors (N),
             [17]=Total Left Force (N), [18]=Total Right Force (N).
    """
    t = data[:, 0]
    total_l = data[:, 17] if data.shape[1] >= 19 else np.sum(data[:, 1:9], axis=1)
    total_r = data[:, 18] if data.shape[1] >= 19 else np.sum(data[:, 9:17], axis=1)

    duration = float(t[-1] - t[0]) if len(t) > 1 else len(data) / fs
    l_mean, l_std = float(np.mean(total_l)), float(np.std(total_l))
    r_mean, r_std = float(np.mean(total_r)), float(np.std(total_r))

    # Stance phase fraction (force > 20N threshold)
    l_stance_ratio = float(np.mean(total_l > 20.0))
    r_stance_ratio = float(np.mean(total_r > 20.0))
    double_support_ratio = float(np.mean((total_l > 20.0) & (total_r > 20.0)))

    # Heel vs Toe ratio (sensors 1-2 heel vs sensors 7-8 toe)
    l_heel = float(np.mean(data[:, 1] + data[:, 2]))
    l_toe = float(np.mean(data[:, 7] + data[:, 8]))
    r_heel = float(np.mean(data[:, 9] + data[:, 10]))
    r_toe = float(np.mean(data[:, 15] + data[:, 16]))

    # Stride interval variability via peak detection on total left/right force
    peaks_l, _ = find_peaks(total_l, height=max(l_mean * 0.6, 50.0), distance=int(0.45 * fs))
    peaks_r, _ = find_peaks(total_r, height=max(r_mean * 0.6, 50.0), distance=int(0.45 * fs))

    def _interval_stats(peaks: np.ndarray) -> tuple[float, float]:
        if len(peaks) < 3:
            return 0.0, 0.0
        ivs = np.diff(peaks) / fs
        m = float(np.mean(ivs))
        cv = float(np.std(ivs) / max(m, 1e-6))
        return m, cv

    l_stride_mean, l_stride_cv = _interval_stats(peaks_l)
    r_stride_mean, r_stride_cv = _interval_stats(peaks_r)

    # FFT cadence on (total_l - total_r)
    diff_sig = (total_l - total_r) - np.mean(total_l - total_r)
    win = np.hanning(len(diff_sig))
    fft_v = np.fft.rfft(diff_sig * win)
    freqs = np.fft.rfftfreq(len(diff_sig), d=1.0 / fs)
    mask = (freqs >= 0.4) & (freqs <= 3.0)
    if np.any(mask):
        bf = freqs[mask]
        bp = np.abs(fft_v[mask]) ** 2
        dom_stride_hz = float(bf[np.argmax(bp)])
        cadence_spm = dom_stride_hz * 2.0 * 60.0
        harm_ratio = float(np.max(bp) / max(float(np.sum(bp)), 1e-9))
    else:
        dom_stride_hz, cadence_spm, harm_ratio = 0.0, 0.0, 0.0

    force_sym = 1.0 - abs(l_mean - r_mean) / max(l_mean + r_mean, 1e-6)
    stride_sym = 1.0 - abs(l_stride_mean - r_stride_mean) / max(l_stride_mean + r_stride_mean, 1e-6)

    return {
        "duration_sec": _safe_float(duration),
        "left_force_mean_n": _safe_float(l_mean),
        "left_force_std_n": _safe_float(l_std),
        "right_force_mean_n": _safe_float(r_mean),
        "right_force_std_n": _safe_float(r_std),
        "force_symmetry_index": _safe_float(np.clip(force_sym, 0.0, 1.0)),
        "left_stance_ratio": _safe_float(l_stance_ratio),
        "right_stance_ratio": _safe_float(r_stance_ratio),
        "double_support_ratio": _safe_float(double_support_ratio),
        "left_heel_toe_ratio": _safe_float(l_heel / max(l_toe, 1e-3)),
        "right_heel_toe_ratio": _safe_float(r_heel / max(r_toe, 1e-3)),
        "left_stride_time_sec": _safe_float(l_stride_mean),
        "left_stride_cv": _safe_float(l_stride_cv),
        "right_stride_time_sec": _safe_float(r_stride_mean),
        "right_stride_cv": _safe_float(r_stride_cv),
        "stride_symmetry_index": _safe_float(np.clip(stride_sym, 0.0, 1.0)),
        "dominant_stride_freq_hz": _safe_float(dom_stride_hz),
        "cadence_steps_per_min": _safe_float(cadence_spm),
        "gait_harmonic_ratio": _safe_float(harm_ratio),
    }
