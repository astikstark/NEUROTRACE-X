"""Unit and model-reproducibility tests for Module A (Voice & Speech)."""

from __future__ import annotations

import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from ml.feature_extraction.voice_features import (
    AudioProcessingError,
    decode_audio_file,
    extract_voice_features,
    preprocess_audio,
    process_voice_file,
)

ROOT_DIR = Path(__file__).resolve().parents[1]


def _make_sustained_vowel_wav(path: Path, sr: int = 16000, duration: float = 2.2, f0: float = 135.0) -> Path:
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
    # Harmonic glottal pulse approximation + mild vibrato
    vib = 1.0 + 0.015 * np.sin(2.0 * np.pi * 5.0 * t)
    sig = (
        0.45 * np.sin(2.0 * np.pi * f0 * vib * t)
        + 0.25 * np.sin(2.0 * np.pi * 2.0 * f0 * vib * t)
        + 0.12 * np.sin(2.0 * np.pi * 3.0 * f0 * vib * t)
        + 0.01 * np.random.default_rng(42).normal(size=len(t))
    )
    sf.write(str(path), sig.astype(np.float32), sr)
    return path


def test_voice_preprocessing_and_feature_extraction(tmp_path: Path) -> None:
    wav_path = _make_sustained_vowel_wav(tmp_path / "sample_vowel.wav")
    art = process_voice_file(wav_path)

    assert art.sample_rate == 16000
    assert art.duration_sec == pytest.approx(2.2, abs=0.05)
    assert 0.0 <= art.silence_ratio <= 1.0
    assert 0.0 <= art.quality_score <= 100.0
    assert art.quality_status in {"good", "fair", "poor"}

    required_keys = [
        "f0_mean_hz",
        "f0_std_hz",
        "jitter_local_pct",
        "shimmer_local_pct",
        "hnr_db",
        "zcr_mean",
        "rms_mean",
        "spectral_centroid_mean_hz",
        "spectral_bandwidth_mean_hz",
        "spectral_rolloff_mean_hz",
        "mfcc_1_mean",
        "mfcc_13_std",
        "intensity_mean_db",
        "voice_stability_index",
    ]
    for key in required_keys:
        assert key in art.features
        assert math.isfinite(art.features[key])
    assert 90.0 <= art.features["f0_mean_hz"] <= 200.0


def test_voice_rejects_empty_silent_and_corrupted_files(tmp_path: Path) -> None:
    # Empty file
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(AudioProcessingError):
        process_voice_file(empty)

    # Corrupted bytes
    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"NOT_A_REAL_AUDIO_FILE_1234567890")
    with pytest.raises(AudioProcessingError):
        decode_audio_file(corrupt)

    # Pure silence
    silent = tmp_path / "silent.wav"
    sf.write(str(silent), np.zeros(16000 * 2, dtype=np.float32), 16000)
    with pytest.raises(AudioProcessingError):
        process_voice_file(silent)

    # Too short (<0.45s)
    short = tmp_path / "short.wav"
    _make_sustained_vowel_wav(short, duration=0.2)
    with pytest.raises(AudioProcessingError):
        process_voice_file(short)


def test_voice_saved_models_reload_and_predict_reproducibly(tmp_path: Path) -> None:
    raw_bundle_path = ROOT_DIR / "ml" / "artifacts" / "voice_raw" / "model_bundle.joblib"
    uci_bundle_path = ROOT_DIR / "ml" / "artifacts" / "voice_uci" / "model_bundle.joblib"
    assert raw_bundle_path.exists(), "voice_raw model artifact must exist after training"
    assert uci_bundle_path.exists(), "voice_uci model artifact must exist after training"

    raw_bundle = joblib.load(raw_bundle_path)
    wav_path = _make_sustained_vowel_wav(tmp_path / "infer.wav")
    art = process_voice_file(wav_path)
    df = pd.DataFrame([[art.features[f] for f in raw_bundle["feature_names"]]], columns=raw_bundle["feature_names"])
    p1 = float(raw_bundle["pipeline"].predict_proba(df)[0, 1])
    p2 = float(raw_bundle["pipeline"].predict_proba(df)[0, 1])
    assert 0.0 <= p1 <= 1.0
    assert p1 == pytest.approx(p2, abs=1e-9)

    uci_bundle = joblib.load(uci_bundle_path)
    uci_csv_path = ROOT_DIR / "datasets" / "voice" / "uci_174" / "parkinsons.data"
    if uci_csv_path.exists():
        uci_df = pd.read_csv(uci_csv_path)
    else:
        uci_indep = joblib.load(ROOT_DIR / "ml" / "artifacts" / "voice_uci" / "independent_test_set.joblib")
        uci_df = uci_indep["X_test"]
    row = uci_df.iloc[[0]][uci_bundle["feature_names"]]
    pu = float(uci_bundle["pipeline"].predict_proba(row)[0, 1])
    assert 0.0 <= pu <= 1.0
