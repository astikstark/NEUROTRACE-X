"""
Voice and Speech Signal Preprocessing & Biomedical Feature Extraction (Module A).

Implements:
1. File validation and multi-format decoding (WAV, FLAC, MP3, M4A, OGG, WEBM)
2. Mono conversion and consistent sample-rate resampling (16,000 Hz)
3. Corrupted / silent / clipped audio detection
4. Energy-based silence detection & STFT spectral-gating noise reduction
5. Peak/RMS normalization and recording quality scoring (0-100)
6. Acoustic biomarker extraction via Praat/Parselmouth, NumPy, and SciPy:
   - Fundamental frequency (F0 mean, min, max, std, CV, PPE)
   - Jitter (local, RAP, PPQ5, DDP)
   - Shimmer (local, dB, APQ3, APQ5, DDA)
   - Harmonics-to-Noise Ratio (HNR) & Noise-to-Harmonics Ratio (NHR)
   - ZCR, RMS energy, Speech Intensity (dB)
   - Spectral centroid, bandwidth, roll-off
   - MFCC 1..13 (mean & std)
   - Voice stability & voiced-segment ratios
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Any

import av
import numpy as np
import parselmouth
import soundfile as sf
from parselmouth.praat import call
from scipy.fft import dct
from scipy.signal import butter, filtfilt, istft, resample_poly, stft

TARGET_SR = 16000
MIN_DURATION_SEC = 0.45
RECOMMENDED_DURATION_SEC = 2.0
MAX_DURATION_SEC = 180.0


class AudioProcessingError(ValueError):
    """Raised when an audio file is corrupted, unreadable, or unusable."""


@dataclass
class VoiceAnalysisArtifacts:
    sample_rate: int
    duration_sec: float
    silence_ratio: float
    snr_db: float
    quality_score: float
    quality_status: str
    warnings: list[str]
    features: dict[str, float]


def _resample_mono(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """High-quality polyphase resampling without numba dependencies."""
    if orig_sr == target_sr:
        return samples.astype(np.float32)
    g = gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    return resample_poly(samples, up, down).astype(np.float32)


def _frame_signal(y: np.ndarray, frame_length: int = 512, hop_length: int = 160) -> np.ndarray:
    """Split 1D audio waveform into overlapping frames (n_frames, frame_length)."""
    if len(y) < frame_length:
        y = np.pad(y, (0, frame_length - len(y)))
    n_frames = 1 + (len(y) - frame_length) // hop_length
    idx = np.arange(frame_length)[None, :] + np.arange(n_frames)[:, None] * hop_length
    return y[idx]


def _mel_filterbank(sr: int, n_fft: int = 512, n_mels: int = 40, fmin: float = 50.0, fmax: float | None = None) -> np.ndarray:
    """Construct triangular Mel-frequency filterbank matrix (n_mels, n_fft // 2 + 1)."""
    if fmax is None:
        fmax = sr / 2.0
    def hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)
    def mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_pts = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_pts = np.array([mel_to_hz(m) for m in mel_pts])
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            for k in range(left, min(center, fb.shape[1])):
                fb[m - 1, k] = (k - left) / (center - left)
        if right > center:
            for k in range(center, min(right, fb.shape[1])):
                fb[m - 1, k] = (right - k) / (right - center)
    return fb


def decode_audio_file(file_path: str | Path, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    """
    Decode audio from WAV/FLAC/MP3/M4A/OGG/WEBM into mono float32 waveform at target_sr.
    Uses soundfile first for PCM/FLAC/OGG, and PyAV (bundled FFmpeg codecs)
    for compressed browser/mobile formats (MP3, M4A, AAC, WEBM).
    """
    path = Path(file_path)
    if not path.exists() or path.stat().st_size == 0:
        raise AudioProcessingError("Audio file is missing or empty.")

    samples: np.ndarray | None = None
    orig_sr: int | None = None

    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        if data.size > 0 and sr > 0:
            samples = np.mean(data, axis=1).astype(np.float32)
            orig_sr = int(sr)
    except Exception:
        samples = None

    if samples is None:
        try:
            with av.open(str(path)) as container:
                audio_streams = [s for s in container.streams if s.type == "audio"]
                if not audio_streams:
                    raise AudioProcessingError("No audio stream found in uploaded file.")
                stream = audio_streams[0]
                resampler = av.AudioResampler(format="fltp", layout="mono", rate=target_sr)
                chunks: list[np.ndarray] = []
                for frame in container.decode(stream):
                    for rf in resampler.resample(frame):
                        arr = rf.to_ndarray()
                        chunks.append((arr[0] if arr.ndim == 2 else arr).astype(np.float32))
                for rf in resampler.resample(None):
                    arr = rf.to_ndarray()
                    chunks.append((arr[0] if arr.ndim == 2 else arr).astype(np.float32))
                if not chunks:
                    raise AudioProcessingError("Decoded audio stream yielded 0 samples.")
                samples = np.concatenate(chunks)
                orig_sr = target_sr
        except AudioProcessingError:
            raise
        except Exception as exc:
            raise AudioProcessingError(f"Unable to decode audio recording: {exc}") from exc

    if samples is None or orig_sr is None or samples.size == 0:
        raise AudioProcessingError("Decoded audio contains no samples.")

    if not np.all(np.isfinite(samples)):
        raise AudioProcessingError("Corrupted audio detected (NaN or Inf values in waveform).")

    if orig_sr != target_sr:
        samples = _resample_mono(samples, orig_sr, target_sr)

    return samples, target_sr


def _bandpass_speech_filter(y: np.ndarray, sr: int) -> np.ndarray:
    """Gentle 60 Hz high-pass filter to strip DC offset and sub-vocal rumble."""
    if len(y) < 32:
        return y
    nyq = 0.5 * sr
    low = min(60.0 / nyq, 0.4)
    b, a = butter(3, low, btype="highpass")
    return filtfilt(b, a, y).astype(np.float32)


def _spectral_noise_reduction(y: np.ndarray, sr: int, silence_mask: np.ndarray) -> np.ndarray:
    """
    Conservative stationary spectral gating noise reduction using noise floor
    estimated from low-energy frames so harmonic vocal formants are preserved.
    """
    nperseg = 512
    noverlap = 512 - 160
    _, _, zxx = stft(y, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap)
    mag = np.abs(zxx)
    phase = np.angle(zxx)

    if np.any(silence_mask) and silence_mask.shape[0] <= mag.shape[1]:
        sil_idx = np.where(silence_mask)[0]
        noise_profile = np.median(mag[:, sil_idx], axis=1, keepdims=True)
    else:
        noise_profile = np.percentile(mag, 15, axis=1, keepdims=True)

    cleaned_mag = np.maximum(mag - 1.15 * noise_profile, 0.15 * mag)
    cleaned_zxx = cleaned_mag * np.exp(1j * phase)
    _, reconstructed = istft(cleaned_zxx, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap)
    if len(reconstructed) >= len(y):
        return reconstructed[: len(y)].astype(np.float32)
    return np.pad(reconstructed, (0, len(y) - len(reconstructed))).astype(np.float32)


def preprocess_audio(
    y: np.ndarray, sr: int
) -> tuple[np.ndarray, float, float, float, str, list[str]]:
    """
    Validate, filter, assess quality, denoise, and normalize audio waveform.
    Returns (normalized_y, duration_sec, silence_ratio, snr_db, quality_status, warnings).
    """
    warnings: list[str] = []
    duration_sec = float(len(y) / sr)

    if duration_sec < MIN_DURATION_SEC:
        raise AudioProcessingError(
            f"Recording too short ({duration_sec:.2f}s). Minimum required is {MIN_DURATION_SEC:.2f}s."
        )
    if duration_sec > MAX_DURATION_SEC:
        warnings.append(f"Audio truncated from {duration_sec:.1f}s to {MAX_DURATION_SEC:.0f}s for analysis.")
        y = y[: int(MAX_DURATION_SEC * sr)]
        duration_sec = float(len(y) / sr)

    if float(np.std(y)) < 1e-6 or float(np.max(np.abs(y))) < 1e-5:
        raise AudioProcessingError("Recording is completely silent or contains zero acoustic energy.")

    clipping_ratio = float(np.mean(np.abs(y) >= 0.995))
    if clipping_ratio > 0.02:
        warnings.append(f"Audio clipping detected in {clipping_ratio * 100:.1f}% of samples; reduce microphone gain.")

    y_hp = _bandpass_speech_filter(y - float(np.mean(y)), sr)

    frames = _frame_signal(y_hp, frame_length=512, hop_length=160)
    frame_rms = np.sqrt(np.mean(frames**2, axis=1))
    if frame_rms.size == 0:
        raise AudioProcessingError("Unable to segment audio into acoustic frames.")

    peak_rms = float(np.percentile(frame_rms, 95))
    noise_rms = float(np.percentile(frame_rms, 15))
    silence_thresh = max(peak_rms * 0.12, 1e-4)
    silence_mask = frame_rms < silence_thresh
    silence_ratio = float(np.mean(silence_mask))

    if silence_ratio > 0.92:
        raise AudioProcessingError(
            "Over 92% of the recording is silence. Please record sustained vowel phonation or clear speech."
        )
    if silence_ratio > 0.65:
        warnings.append("High silence ratio detected (>65%). Sustained phonation improves acoustic stability.")

    snr_db = float(20.0 * np.log10((peak_rms + 1e-8) / (noise_rms + 1e-8)))
    snr_db = float(np.clip(snr_db, 0.0, 60.0))
    if snr_db < 10.0:
        warnings.append(f"Low estimated SNR ({snr_db:.1f} dB). Background noise may affect jitter/shimmer accuracy.")

    if duration_sec < RECOMMENDED_DURATION_SEC:
        warnings.append(
            f"Short recording ({duration_sec:.2f}s). At least {RECOMMENDED_DURATION_SEC:.0f}s of sustained speech is recommended."
        )

    y_denoised = _spectral_noise_reduction(y_hp, sr, silence_mask)
    max_amp = float(np.max(np.abs(y_denoised)))
    if max_amp > 1e-6:
        y_norm = (y_denoised / max_amp * 0.92).astype(np.float32)
    else:
        y_norm = y_denoised

    score = 100.0
    if duration_sec < RECOMMENDED_DURATION_SEC:
        score -= (RECOMMENDED_DURATION_SEC - duration_sec) * 18.0
    if silence_ratio > 0.35:
        score -= (silence_ratio - 0.35) * 60.0
    if snr_db < 18.0:
        score -= (18.0 - snr_db) * 2.5
    if clipping_ratio > 0.005:
        score -= min(25.0, clipping_ratio * 400.0)
    quality_score = float(np.clip(score, 5.0, 100.0))
    quality_status = "good" if quality_score >= 75.0 else ("fair" if quality_score >= 50.0 else "poor")

    return y_norm, duration_sec, silence_ratio, snr_db, quality_status, warnings


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def extract_voice_features(y: np.ndarray, sr: int) -> tuple[dict[str, float], list[str]]:
    """
    Extract acoustic perturbation and spectral features using Praat/Parselmouth + NumPy/SciPy.
    Returns (features_dict, extraction_warnings).
    """
    warnings: list[str] = []
    feats: dict[str, float] = {}

    # 1. Praat / Parselmouth acoustic perturbation & voice quality features
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=float(sr))
    pitch = snd.to_pitch_ac(time_step=0.01, pitch_floor=65.0, pitch_ceiling=450.0)
    f0_values = pitch.selected_array["frequency"]
    voiced_f0 = f0_values[f0_values > 0]

    total_frames = max(int(len(f0_values)), 1)
    voiced_fraction = float(len(voiced_f0) / total_frames)
    feats["voiced_fraction"] = voiced_fraction

    if len(voiced_f0) >= 5:
        feats["f0_mean_hz"] = _safe_float(np.mean(voiced_f0))
        feats["f0_std_hz"] = _safe_float(np.std(voiced_f0))
        feats["f0_min_hz"] = _safe_float(np.min(voiced_f0))
        feats["f0_max_hz"] = _safe_float(np.max(voiced_f0))
        feats["f0_cv"] = _safe_float(feats["f0_std_hz"] / max(feats["f0_mean_hz"], 1e-6))
        feats["pitch_range_hz"] = _safe_float(feats["f0_max_hz"] - feats["f0_min_hz"])
        semitones = 12.0 * np.log2(np.maximum(voiced_f0, 1e-3) / max(float(np.median(voiced_f0)), 1e-3))
        hist, _ = np.histogram(semitones, bins=24, density=True)
        hist = hist[hist > 0]
        probs = hist / np.sum(hist) if np.sum(hist) > 0 else np.array([1.0])
        feats["ppe"] = _safe_float(-np.sum(probs * np.log2(probs)) / np.log2(24.0))
    else:
        warnings.append("Insufficient voiced pitch frames detected; Praat perturbation metrics defaulted.")
        for k in ("f0_mean_hz", "f0_std_hz", "f0_min_hz", "f0_max_hz", "f0_cv", "pitch_range_hz", "ppe"):
            feats[k] = 0.0

    is_voiced = (f0_values > 0).astype(int)
    transitions = np.diff(is_voiced)
    feats["voiced_breaks_count"] = float(np.sum(transitions == -1))

    try:
        point_process = call(snd, "To PointProcess (periodic, cc)", 65.0, 450.0)
        feats["jitter_local_pct"] = _safe_float(call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)) * 100.0
        feats["jitter_rap_pct"] = _safe_float(call(point_process, "Get jitter (rap)", 0, 0, 0.0001, 0.02, 1.3)) * 100.0
        feats["jitter_ppq5_pct"] = _safe_float(call(point_process, "Get jitter (ppq5)", 0, 0, 0.0001, 0.02, 1.3)) * 100.0
        feats["jitter_ddp_pct"] = _safe_float(call(point_process, "Get jitter (ddp)", 0, 0, 0.0001, 0.02, 1.3)) * 100.0

        feats["shimmer_local_pct"] = _safe_float(call([snd, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)) * 100.0
        feats["shimmer_db"] = _safe_float(call([snd, point_process], "Get shimmer (local_dB)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
        feats["shimmer_apq3_pct"] = _safe_float(call([snd, point_process], "Get shimmer (apq3)", 0, 0, 0.0001, 0.02, 1.3, 1.6)) * 100.0
        feats["shimmer_apq5_pct"] = _safe_float(call([snd, point_process], "Get shimmer (apq5)", 0, 0, 0.0001, 0.02, 1.3, 1.6)) * 100.0
        feats["shimmer_dda_pct"] = _safe_float(call([snd, point_process], "Get shimmer (dda)", 0, 0, 0.0001, 0.02, 1.3, 1.6)) * 100.0
    except Exception:
        warnings.append("Praat PointProcess perturbation failed on segment; fallback zeros recorded.")
        for k in (
            "jitter_local_pct", "jitter_rap_pct", "jitter_ppq5_pct", "jitter_ddp_pct",
            "shimmer_local_pct", "shimmer_db", "shimmer_apq3_pct", "shimmer_apq5_pct", "shimmer_dda_pct",
        ):
            feats[k] = 0.0

    try:
        harmonicity = call(snd, "To Harmonicity (cc)", 0.01, 65.0, 0.1, 1.0)
        hnr = _safe_float(call(harmonicity, "Get mean", 0, 0), 12.0)
        feats["hnr_db"] = hnr
        feats["nhr"] = _safe_float(10.0 ** (-hnr / 10.0), 0.05)
    except Exception:
        feats["hnr_db"] = 0.0
        feats["nhr"] = 1.0

    try:
        intensity = snd.to_intensity(minimum_pitch=65.0, time_step=0.01)
        int_vals = intensity.values[0]
        finite_int = int_vals[np.isfinite(int_vals)]
        feats["intensity_mean_db"] = _safe_float(np.mean(finite_int), 0.0)
        feats["intensity_std_db"] = _safe_float(np.std(finite_int), 0.0)
    except Exception:
        feats["intensity_mean_db"] = 0.0
        feats["intensity_std_db"] = 0.0

    # 2. Pure NumPy/SciPy frame time-domain + spectral + MFCC features
    n_fft = 512
    hop = 160
    frames = _frame_signal(y, frame_length=n_fft, hop_length=hop)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    signs = np.signbit(frames)
    zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1)

    win = np.hanning(n_fft)[None, :]
    spec = np.fft.rfft(frames * win, axis=1)
    mag = np.abs(spec)
    power = mag**2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    mag_sum = np.maximum(np.sum(mag, axis=1, keepdims=True), 1e-12)
    centroid = np.sum(mag * freqs[None, :], axis=1) / mag_sum[:, 0]
    bandwidth = np.sqrt(
        np.sum(mag * ((freqs[None, :] - centroid[:, None]) ** 2), axis=1) / mag_sum[:, 0]
    )

    cum_energy = np.cumsum(power, axis=1)
    total_energy = np.maximum(cum_energy[:, -1:], 1e-12)
    rolloff_idx = np.argmax(cum_energy >= 0.85 * total_energy, axis=1)
    rolloff = freqs[rolloff_idx]

    # MFCC 1..13 via Mel filterbank + log + DCT-II
    mel_fb = _mel_filterbank(sr, n_fft=n_fft, n_mels=40)
    mel_energy = np.maximum(power @ mel_fb.T, 1e-10)
    log_mel = np.log(mel_energy)
    mfccs = dct(log_mel, type=2, axis=1, norm="ortho")[:, :13]

    feats["zcr_mean"] = _safe_float(np.mean(zcr))
    feats["zcr_std"] = _safe_float(np.std(zcr))
    feats["rms_mean"] = _safe_float(np.mean(rms))
    feats["rms_std"] = _safe_float(np.std(rms))
    feats["spectral_centroid_mean_hz"] = _safe_float(np.mean(centroid))
    feats["spectral_centroid_std_hz"] = _safe_float(np.std(centroid))
    feats["spectral_bandwidth_mean_hz"] = _safe_float(np.mean(bandwidth))
    feats["spectral_bandwidth_std_hz"] = _safe_float(np.std(bandwidth))
    feats["spectral_rolloff_mean_hz"] = _safe_float(np.mean(rolloff))
    feats["spectral_rolloff_std_hz"] = _safe_float(np.std(rolloff))

    for idx in range(13):
        feats[f"mfcc_{idx + 1}_mean"] = _safe_float(np.mean(mfccs[:, idx]))
        feats[f"mfcc_{idx + 1}_std"] = _safe_float(np.std(mfccs[:, idx]))

    jitter_pen = min(feats["jitter_local_pct"] / 3.0, 1.0)
    shimmer_pen = min(feats["shimmer_local_pct"] / 10.0, 1.0)
    hnr_norm = float(np.clip(feats["hnr_db"] / 30.0, 0.0, 1.0))
    stability = 0.4 * voiced_fraction + 0.3 * hnr_norm + 0.15 * (1.0 - jitter_pen) + 0.15 * (1.0 - shimmer_pen)
    feats["voice_stability_index"] = _safe_float(np.clip(stability, 0.0, 1.0))

    return feats, warnings


def process_voice_file(file_path: str | Path) -> VoiceAnalysisArtifacts:
    """Full end-to-end voice preprocessing and feature extraction pipeline."""
    y, sr = decode_audio_file(file_path, target_sr=TARGET_SR)
    y_norm, duration_sec, silence_ratio, snr_db, _, prep_warnings = preprocess_audio(y, sr)
    features, ext_warnings = extract_voice_features(y_norm, sr)

    score = 100.0
    if duration_sec < RECOMMENDED_DURATION_SEC:
        score -= (RECOMMENDED_DURATION_SEC - duration_sec) * 18.0
    if silence_ratio > 0.35:
        score -= (silence_ratio - 0.35) * 60.0
    if snr_db < 18.0:
        score -= (18.0 - snr_db) * 2.5
    if features.get("voiced_fraction", 0.0) < 0.25:
        score -= 20.0
        ext_warnings.append("Low voiced speech fraction (<25%); ensure vocal phonation is captured.")
    quality_score = float(np.clip(score, 5.0, 100.0))
    quality_status = "good" if quality_score >= 75.0 else ("fair" if quality_score >= 50.0 else "poor")

    return VoiceAnalysisArtifacts(
        sample_rate=sr,
        duration_sec=duration_sec,
        silence_ratio=silence_ratio,
        snr_db=snr_db,
        quality_score=quality_score,
        quality_status=quality_status,
        warnings=prep_warnings + ext_warnings,
        features=features,
    )
