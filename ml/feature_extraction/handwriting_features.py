"""
Handwriting, Spiral & Tremor Signal Processing and OpenCV Feature Extraction (Module B).

Implements:
1. OpenCV image-processing pipeline:
   - Grayscale rendering / decoding
   - Gaussian noise removal
   - Otsu thresholding
   - Contour extraction & boundary detection
   - Image normalization & geometric feature extraction
2. Kinematic & signal-processing trajectory pipeline:
   - Stroke continuity, speed, acceleration, dimensionless jerk
   - Archimedean spiral fit / line deviation / circle radial deviation
   - Discrete curvature variation & path smoothness
   - Uniformly resampled FFT spectrum for 3-7 Hz (Parkinsonian) and 7-12 Hz (physiological/action) tremor oscillations
3. Processed visual overlay generation (base64 PNG) for dashboard & PDF reports.
"""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np
from scipy.interpolate import interp1d


class HandwritingProcessingError(ValueError):
    """Raised when drawing input is invalid, degenerate, or unreadable."""


@dataclass
class HandwritingAnalysisArtifacts:
    stroke_count: int
    point_count: int
    duration_sec: float
    quality_score: float
    quality_status: str
    warnings: list[str]
    features: dict[str, float]
    spectrum_summary: list[dict[str, float]]
    processed_preview_b64: str


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def _split_strokes(points: Sequence[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group sequential points into pen-down continuous strokes."""
    strokes: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for pt in points:
        ev = pt.get("event", "move")
        if ev == "down" and current:
            strokes.append(current)
            current = [pt]
        else:
            current.append(pt)
        if ev == "up" and current:
            strokes.append(current)
            current = []
    if current:
        strokes.append(current)
    return [s for s in strokes if len(s) >= 1]


def _render_trajectory_grayscale(
    strokes: list[list[dict[str, Any]]],
    canvas_w: int,
    canvas_h: int,
    out_size: int = 512,
) -> np.ndarray:
    """Render strokes onto a clean grayscale canvas normalized to out_size x out_size."""
    canvas = np.zeros((out_size, out_size), dtype=np.uint8)
    sx = out_size / max(float(canvas_w), 1.0)
    sy = out_size / max(float(canvas_h), 1.0)

    for stroke in strokes:
        if len(stroke) == 1:
            px = int(np.clip(round(stroke[0]["x"] * sx), 0, out_size - 1))
            py = int(np.clip(round(stroke[0]["y"] * sy), 0, out_size - 1))
            cv2.circle(canvas, (px, py), 2, 255, -1, lineType=cv2.LINE_AA)
            continue
        for i in range(1, len(stroke)):
            x1 = int(np.clip(round(stroke[i - 1]["x"] * sx), 0, out_size - 1))
            y1 = int(np.clip(round(stroke[i - 1]["y"] * sy), 0, out_size - 1))
            x2 = int(np.clip(round(stroke[i]["x"] * sx), 0, out_size - 1))
            y2 = int(np.clip(round(stroke[i]["y"] * sy), 0, out_size - 1))
            cv2.line(canvas, (x1, y1), (x2, y2), 255, thickness=3, lineType=cv2.LINE_AA)
    return canvas


def _opencv_image_pipeline(
    gray: np.ndarray,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """
    Execute OpenCV preprocessing & geometric feature extraction:
    1. Gaussian blur noise removal
    2. Otsu thresholding
    3. Contour extraction & boundary detection
    4. Normalized canonical ROI projection
    """
    blurred = cv2.GaussianBlur(gray, (5, 5), 0.8)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = binary.shape
    ink_pixels = int(np.count_nonzero(binary))
    ink_density = float(ink_pixels / max(h * w, 1))

    if not contours:
        return (
            {
                "img_ink_density": ink_density,
                "img_contour_count": 0.0,
                "img_bbox_aspect_ratio": 1.0,
                "img_solidity": 0.0,
                "img_extent": 0.0,
                "img_perimeter_norm": 0.0,
                "img_spatial_dispersion": 0.0,
            },
            binary,
            np.zeros_like(binary),
        )

    all_pts = np.vstack(contours)
    bx, by, bw, bh = cv2.boundingRect(all_pts)
    hull = cv2.convexHull(all_pts)
    hull_area = float(cv2.contourArea(hull))
    total_contour_area = float(sum(cv2.contourArea(c) for c in contours))
    total_perimeter = float(sum(cv2.arcLength(c, closed=False) for c in contours))

    # Image normalization: extract bounding box and center into 256x256 canonical frame
    roi = binary[by : by + bh, bx : bx + bw]
    norm_size = 256
    norm_canvas = np.zeros((norm_size, norm_size), dtype=np.uint8)
    if bw > 0 and bh > 0:
        scale = min((norm_size - 24) / bw, (norm_size - 24) / bh)
        nw = max(1, int(round(bw * scale)))
        nh = max(1, int(round(bh * scale)))
        resized = cv2.resize(roi, (nw, nh), interpolation=cv2.INTER_AREA)
        ox = (norm_size - nw) // 2
        oy = (norm_size - nh) // 2
        norm_canvas[oy : oy + nh, ox : ox + nw] = resized

    # Spatial dispersion around ink centroid
    ys, xs = np.nonzero(norm_canvas)
    if len(xs) > 0:
        cx, cy = float(np.mean(xs)), float(np.mean(ys))
        dispersion = float(np.mean(np.hypot(xs - cx, ys - cy)) / norm_size)
    else:
        dispersion = 0.0

    geo_features = {
        "img_ink_density": _safe_float(ink_density),
        "img_contour_count": float(len(contours)),
        "img_bbox_aspect_ratio": _safe_float(bw / max(bh, 1)),
        "img_solidity": _safe_float(total_contour_area / max(hull_area, 1.0)),
        "img_extent": _safe_float(total_contour_area / max(float(bw * bh), 1.0)),
        "img_perimeter_norm": _safe_float(total_perimeter / max(float(w + h), 1.0)),
        "img_spatial_dispersion": _safe_float(dispersion),
    }
    return geo_features, binary, norm_canvas


def _fit_reference_deviation(
    xs: np.ndarray, ys: np.ndarray, task_type: str
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Compute geometric deviation residuals relative to the expected shape:
    - spiral: fitted Archimedean spiral r(theta) = a + b*theta around center
    - circle: fitted circle radius residuals
    - line: orthogonal distance from PCA major line axis
    - freehand: distance from local Savitzky-Golay smoothed centerline
    """
    n = len(xs)
    if n < 6:
        return np.zeros(n, dtype=np.float64), {
            "line_deviation_px": 0.0,
            "radial_error_mean": 0.0,
            "radial_error_std": 0.0,
            "radial_error_max": 0.0,
            "spiral_regularity": 1.0,
        }

    # Normalize coordinates to unit scale for scale-invariant comparison
    span = max(float(np.ptp(xs)), float(np.ptp(ys)), 1.0)
    if task_type == "spiral":
        # Center at initial point (typical spiral starts near center)
        cx, cy = float(xs[0]), float(ys[0])
        dx = xs - cx
        dy = ys - cy
        r = np.hypot(dx, dy)
        theta = np.unwrap(np.arctan2(dy, dx))
        # Ensure positive progression direction
        if theta[-1] < theta[0]:
            theta = -theta
        theta_shift = theta - theta[0]
        # Linear least squares fit r = a + b * theta_shift
        if np.std(theta_shift) > 1e-4:
            coeffs = np.polyfit(theta_shift, r, 1)
            r_fit = np.polyval(coeffs, theta_shift)
        else:
            r_fit = np.full_like(r, np.mean(r))
        residuals = np.abs(r - r_fit) / span
        # Spiral monotonicity / regularity
        dr = np.diff(r)
        mono_ratio = float(np.mean(dr >= -0.005 * span)) if len(dr) > 0 else 1.0
        rel_err = float(np.mean(residuals))
        regularity = float(np.clip(0.55 * mono_ratio + 0.45 * math.exp(-8.0 * rel_err), 0.0, 1.0))
        return residuals, {
            "line_deviation_px": _safe_float(np.mean(np.abs(r - r_fit))),
            "radial_error_mean": _safe_float(rel_err),
            "radial_error_std": _safe_float(np.std(residuals)),
            "radial_error_max": _safe_float(np.max(residuals)),
            "spiral_regularity": _safe_float(regularity),
        }

    if task_type == "circle":
        cx, cy = float(np.mean(xs)), float(np.mean(ys))
        r = np.hypot(xs - cx, ys - cy)
        r_mean = max(float(np.mean(r)), 1.0)
        residuals = np.abs(r - r_mean) / span
        regularity = float(np.clip(math.exp(-8.0 * float(np.mean(residuals))), 0.0, 1.0))
        return residuals, {
            "line_deviation_px": _safe_float(np.mean(np.abs(r - r_mean))),
            "radial_error_mean": _safe_float(np.mean(residuals)),
            "radial_error_std": _safe_float(np.std(residuals)),
            "radial_error_max": _safe_float(np.max(residuals)),
            "spiral_regularity": _safe_float(regularity),
        }

    if task_type == "line":
        # Distance to line joining first and last point
        p1 = np.array([xs[0], ys[0]], dtype=np.float64)
        p2 = np.array([xs[-1], ys[-1]], dtype=np.float64)
        vec = p2 - p1
        norm_v = float(np.linalg.norm(vec))
        if norm_v < 1e-3:
            pts = np.column_stack([xs, ys])
            dists = np.linalg.norm(pts - np.mean(pts, axis=0), axis=1)
        else:
            unit_v = vec / norm_v
            pts = np.column_stack([xs - p1[0], ys - p1[1]])
            proj = np.outer(pts @ unit_v, unit_v)
            perp = pts - proj
            dists = np.linalg.norm(perp, axis=1)
        residuals = dists / span
        regularity = float(np.clip(math.exp(-10.0 * float(np.mean(residuals))), 0.0, 1.0))
        return residuals, {
            "line_deviation_px": _safe_float(np.mean(dists)),
            "radial_error_mean": _safe_float(np.mean(residuals)),
            "radial_error_std": _safe_float(np.std(residuals)),
            "radial_error_max": _safe_float(np.max(residuals)),
            "spiral_regularity": _safe_float(regularity),
        }

    # Freehand: deviation from moving average smoothed trajectory
    win = min(11, n if n % 2 == 1 else n - 1)
    win = max(win, 3)
    kernel = np.ones(win) / win
    xs_smooth = np.convolve(np.pad(xs, win // 2, mode="edge"), kernel, mode="valid")[:n]
    ys_smooth = np.convolve(np.pad(ys, win // 2, mode="edge"), kernel, mode="valid")[:n]
    dists = np.hypot(xs - xs_smooth, ys - ys_smooth)
    residuals = dists / span
    regularity = float(np.clip(math.exp(-12.0 * float(np.mean(residuals))), 0.0, 1.0))
    return residuals, {
        "line_deviation_px": _safe_float(np.mean(dists)),
        "radial_error_mean": _safe_float(np.mean(residuals)),
        "radial_error_std": _safe_float(np.std(residuals)),
        "radial_error_max": _safe_float(np.max(residuals)),
        "spiral_regularity": _safe_float(regularity),
    }


def _compute_tremor_fft(
    ts_sec: np.ndarray, signal: np.ndarray, fs_resample: float = 100.0
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """
    Resample irregular pointer events to uniform 100 Hz grid and extract FFT tremor spectrum.
    Focuses on Parkinsonian resting/postural tremor (3-7 Hz) and action tremor (7-12 Hz).
    """
    duration = float(ts_sec[-1] - ts_sec[0])
    if duration < 0.35 or len(ts_sec) < 12:
        return (
            {
                "dominant_freq_hz": 0.0,
                "tremor_power_3_7hz": 0.0,
                "tremor_power_7_12hz": 0.0,
                "tremor_band_ratio": 0.0,
                "spectral_entropy": 0.0,
            },
            [],
        )

    # Deduplicate strictly non-decreasing timestamps for interpolation
    unique_mask = np.concatenate([[True], np.diff(ts_sec) > 1e-5])
    t_u = ts_sec[unique_mask]
    s_u = signal[unique_mask]
    if len(t_u) < 8:
        return (
            {
                "dominant_freq_hz": 0.0,
                "tremor_power_3_7hz": 0.0,
                "tremor_power_7_12hz": 0.0,
                "tremor_band_ratio": 0.0,
                "spectral_entropy": 0.0,
            },
            [],
        )

    n_grid = max(int(round((t_u[-1] - t_u[0]) * fs_resample)), 32)
    t_grid = np.linspace(t_u[0], t_u[-1], n_grid)
    interp_fn = interp1d(t_u, s_u, kind="linear", fill_value="extrapolate")
    s_grid = interp_fn(t_grid)
    s_grid = s_grid - np.mean(s_grid)

    win = np.hanning(len(s_grid))
    fft_vals = np.fft.rfft(s_grid * win)
    freqs = np.fft.rfftfreq(len(s_grid), d=1.0 / fs_resample)
    power = (np.abs(fft_vals) ** 2) / max(len(s_grid), 1)

    valid_band = (freqs >= 0.5) & (freqs <= 20.0)
    freqs_b = freqs[valid_band]
    power_b = power[valid_band]
    total_power = float(np.sum(power_b)) + 1e-12

    band_3_7 = (freqs >= 3.0) & (freqs <= 7.0)
    band_7_12 = (freqs > 7.0) & (freqs <= 12.0)

    p_3_7 = float(np.sum(power[band_3_7]) / total_power)
    p_7_12 = float(np.sum(power[band_7_12]) / total_power)
    dom_freq = float(freqs_b[np.argmax(power_b)]) if len(freqs_b) > 0 else 0.0

    probs = power_b / total_power
    probs = probs[probs > 0]
    spec_ent = float(-np.sum(probs * np.log2(probs)) / max(np.log2(max(len(power_b), 2)), 1.0))

    # Downsample spectrum to <= 40 bins for clean JSON response
    spectrum_summary: list[dict[str, float]] = []
    if len(freqs_b) > 0:
        step = max(1, len(freqs_b) // 40)
        for f_val, p_val in zip(freqs_b[::step], power_b[::step]):
            spectrum_summary.append(
                {
                    "freq_hz": round(float(f_val), 2),
                    "power_norm": round(float(p_val / total_power), 5),
                }
            )

    return (
        {
            "dominant_freq_hz": _safe_float(dom_freq),
            "tremor_power_3_7hz": _safe_float(p_3_7),
            "tremor_power_7_12hz": _safe_float(p_7_12),
            "tremor_band_ratio": _safe_float(p_3_7 + p_7_12),
            "spectral_entropy": _safe_float(spec_ent),
        },
        spectrum_summary,
    )


def _generate_processed_preview(
    gray: np.ndarray,
    strokes: list[list[dict[str, Any]]],
    residuals: np.ndarray,
    canvas_w: int,
    canvas_h: int,
) -> str:
    """Create a dark futuristic OpenCV overlay PNG encoded in base64."""
    size = 512
    vis = np.zeros((size, size, 3), dtype=np.uint8)
    vis[:, :] = (20, 12, 6)  # Deep navy-slate BGR background

    # Subtle grid
    for g in range(64, size, 64):
        cv2.line(vis, (g, 0), (g, size), (42, 28, 16), 1)
        cv2.line(vis, (0, g), (size, g), (42, 28, 16), 1)

    # Contour boundary box from Otsu threshold
    _, binary = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        all_pts = np.vstack(contours)
        bx, by, bw, bh = cv2.boundingRect(all_pts)
        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (180, 120, 40), 1)

    # Color segments by local deviation residual (cyan = smooth, amber/coral = higher irregularity)
    sx = size / max(float(canvas_w), 1.0)
    sy = size / max(float(canvas_h), 1.0)
    res_scale = max(float(np.percentile(residuals, 95)) if len(residuals) > 0 else 0.05, 0.02)

    idx = 0
    for stroke in strokes:
        for i in range(len(stroke)):
            if i > 0:
                p0 = stroke[i - 1]
                p1 = stroke[i]
                x1 = int(np.clip(round(p0["x"] * sx), 0, size - 1))
                y1 = int(np.clip(round(p0["y"] * sy), 0, size - 1))
                x2 = int(np.clip(round(p1["x"] * sx), 0, size - 1))
                y2 = int(np.clip(round(p1["y"] * sy), 0, size - 1))
                r_val = float(residuals[min(idx, len(residuals) - 1)]) if len(residuals) > 0 else 0.0
                ratio = float(np.clip(r_val / res_scale, 0.0, 1.0))
                # BGR interpolate cyan (245, 210, 40) -> amber/crimson (80, 110, 255)
                color = (
                    int(245 - ratio * 165),
                    int(210 - ratio * 100),
                    int(40 + ratio * 215),
                )
                cv2.line(vis, (x1, y1), (x2, y2), color, 3, lineType=cv2.LINE_AA)
            idx += 1

    ok, buf = cv2.imencode(".png", vis)
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def process_handwriting_points(
    points: Sequence[dict[str, Any]],
    task_type: str = "spiral",
    canvas_width: int = 500,
    canvas_height: int = 500,
) -> HandwritingAnalysisArtifacts:
    """
    Analyze interactive drawing trajectory points + OpenCV rendered image.
    Returns comprehensive kinematic, geometric, and spectral tremor features.
    """
    if len(points) < 5:
        raise HandwritingProcessingError("At least 5 coordinate points are required.")

    xs = np.array([float(p["x"]) for p in points], dtype=np.float64)
    ys = np.array([float(p["y"]) for p in points], dtype=np.float64)
    ts_ms = np.array([float(p["t"]) for p in points], dtype=np.float64)

    if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys)) and np.all(np.isfinite(ts_ms))):
        raise HandwritingProcessingError("Drawing trajectory contains NaN or Inf coordinates.")

    strokes = _split_strokes(points)
    stroke_count = len(strokes)
    duration_sec = float(max((ts_ms[-1] - ts_ms[0]) / 1000.0, 0.0))

    # Path length check
    dx = np.diff(xs)
    dy = np.diff(ys)
    step_dists = np.hypot(dx, dy)
    total_path_len = float(np.sum(step_dists))
    if total_path_len < 15.0:
        raise HandwritingProcessingError(
            "Drawing trajectory is too small (<15 px total path length). Draw a larger pattern."
        )

    warnings: list[str] = []
    if duration_sec < 0.4:
        warnings.append("Very rapid drawing (<0.4s); tremor frequency resolution is limited.")
    if len(points) < 25:
        warnings.append("Sparse coordinate stream (<25 points); smoother sampling improves spectral estimates.")

    # Speed, acceleration, jerk
    dt = np.maximum(np.diff(ts_ms) / 1000.0, 1e-3)
    speeds = step_dists / dt
    # Filter absurd pointer jumps from pen-up to next pen-down
    pen_down_steps = np.ones_like(speeds, dtype=bool)
    for idx in range(len(points) - 1):
        if points[idx].get("event") == "up" or points[idx + 1].get("event") == "down":
            pen_down_steps[idx] = False
    valid_speeds = speeds[pen_down_steps] if np.any(pen_down_steps) else speeds

    speed_mean = float(np.mean(valid_speeds))
    speed_std = float(np.std(valid_speeds))
    speed_cv = float(speed_std / max(speed_mean, 1e-6))

    acc = np.diff(valid_speeds) / np.maximum(dt[: len(valid_speeds) - 1], 1e-3) if len(valid_speeds) > 2 else np.array([0.0])
    jerk = np.diff(acc) / np.maximum(dt[: len(acc) - 1], 1e-3) if len(acc) > 2 else np.array([0.0])
    acc_mean = float(np.mean(np.abs(acc)))
    acc_std = float(np.std(acc))
    rms_jerk = float(np.sqrt(np.mean(jerk**2)))
    norm_jerk = float(rms_jerk * (max(duration_sec, 0.1) ** 2.5) / max(total_path_len, 1.0))
    path_smoothness = float(np.clip(1.0 / (1.0 + math.log1p(max(norm_jerk, 0.0))), 0.0, 1.0))

    # Discrete curvature along trajectory
    angles = np.arctan2(dy, dx)
    dtheta = np.abs(np.unwrap(np.diff(angles))) if len(angles) > 1 else np.array([0.0])
    seg_len = np.maximum(step_dists[1:], 1.0) if len(step_dists) > 1 else np.array([1.0])
    curvature = dtheta / seg_len
    curvature_mean = float(np.mean(curvature))
    curvature_std = float(np.std(curvature))

    # Reference geometry fit & residuals
    residuals, dev_feats = _fit_reference_deviation(xs, ys, task_type)

    # Tremor FFT on radial deviation signal + speed signal
    ts_sec = (ts_ms - ts_ms[0]) / 1000.0
    fft_feats, spectrum_summary = _compute_tremor_fft(ts_sec, residuals)

    # OpenCV image processing pipeline
    gray = _render_trajectory_grayscale(strokes, canvas_width, canvas_height, out_size=512)
    cv_feats, _, _ = _opencv_image_pipeline(gray)
    preview_b64 = _generate_processed_preview(gray, strokes, residuals, canvas_width, canvas_height)

    # Continuity
    pen_lifts = max(stroke_count - 1, 0)
    stroke_continuity = float(np.clip(1.0 / (1.0 + 0.35 * pen_lifts), 0.0, 1.0))

    features: dict[str, float] = {
        "total_path_length_px": _safe_float(total_path_len),
        "duration_sec": _safe_float(duration_sec),
        "stroke_count": float(stroke_count),
        "stroke_continuity": _safe_float(stroke_continuity),
        "drawing_speed_mean_px_s": _safe_float(speed_mean),
        "drawing_speed_std_px_s": _safe_float(speed_std),
        "drawing_speed_cv": _safe_float(speed_cv),
        "acceleration_mean": _safe_float(acc_mean),
        "acceleration_std": _safe_float(acc_std),
        "normalized_jerk": _safe_float(norm_jerk),
        "path_smoothness": _safe_float(path_smoothness),
        "curvature_mean": _safe_float(curvature_mean),
        "curvature_variation": _safe_float(curvature_std),
        "spatial_irregularity": _safe_float(1.0 - dev_feats["spiral_regularity"]),
        **dev_feats,
        **fft_feats,
        **cv_feats,
    }

    # Recording quality score
    q = 100.0
    if len(points) < 35:
        q -= (35 - len(points)) * 1.2
    if duration_sec < 1.2:
        q -= (1.2 - duration_sec) * 20.0
    if total_path_len < 120.0:
        q -= (120.0 - total_path_len) * 0.25
    quality_score = float(np.clip(q, 10.0, 100.0))
    quality_status = "good" if quality_score >= 75 else ("fair" if quality_score >= 50 else "poor")

    return HandwritingAnalysisArtifacts(
        stroke_count=stroke_count,
        point_count=len(points),
        duration_sec=duration_sec,
        quality_score=quality_score,
        quality_status=quality_status,
        warnings=warnings,
        features=features,
        spectrum_summary=spectrum_summary,
        processed_preview_b64=preview_b64,
    )
