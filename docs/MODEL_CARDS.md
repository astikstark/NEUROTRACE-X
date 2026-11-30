# NEUROTRACE X — Model Cards

All metrics below are **actual measured held-out test set results** from `scripts/train_all.py` (`ml/reports/*_report.json`) evaluated under strict participant-disjoint splitting.

---

## Model Card 1: `voice_raw` (Workflow B — Raw Audio Waveform Screening)
- **Version:** `voice-raw-figshare-v1.0`
- **Selected Architecture:** `LogisticRegression` (`C=0.1`, L2)
- **Training Dataset:** Figshare Voice Samples for PwPD & HC (`DOI: 10.6084/m9.figshare.23849127`, CC BY 4.0)
- **Cohort Split:** 81 WAV recordings (40 PD, 41 HC) -> Train 56, Val 12, Test 13 (participant-disjoint)
- **Input Schema (59 features):** 16 kHz Praat/Parselmouth F0, Jitter, Shimmer, HNR, NHR, PPE, Intensity + pure NumPy/SciPy ZCR, RMS, Spectral Centroid/Bandwidth/Roll-off, and MFCC 1–13 (mean & std)
- **Held-Out Test Metrics (`n=13`):**
  - Accuracy: `0.4615` | Precision: `0.4000` | Recall / Sensitivity: `0.3333` | Specificity: `0.5714`
  - F1-Score: `0.3636` | ROC-AUC: `0.5952` | PR-AUC: `0.6093`
  - Confusion Matrix: `TN=4, FP=3, FN=4, TP=2`
  - Calibration: `Brier=0.2697`, `ECE=0.3093` -> **`is_calibrated = False`** (explicitly flagged as unadjusted score)
- **Top SHAP Drivers:** `mfcc_12_std`, `mfcc_13_std`, `mfcc_1_std`, `spectral_rolloff_mean_hz`, `mfcc_9_mean`
- **Known Limitations:** Modest cohort size (`n=81` recordings total, `n=13` test) limits raw audio generalization across microphone hardware. Note that `RandomForest` achieved higher CV/test AUC in comparison logs (`ml/reports/voice_raw_report.json`), illustrating small-cohort selection sensitivity.

---

## Model Card 2: `voice_uci` (Workflow A1 — UCI ID 174 Tabular Acoustic Descriptors)
- **Version:** `voice-uci174-v1.0`
- **Selected Architecture:** `RandomForest`
- **Training Dataset:** UCI Parkinson's Dataset (ID 174, Little et al., CC BY 4.0)
- **Cohort Split:** 32 unique participant IDs (195 samples) -> Train 22 subjects (`135` rows), Val 4 subjects (`24` rows), Test 6 subjects (`36` rows)
- **Input Schema:** 22 pre-extracted UCI acoustic features (`MDVP:Fo(Hz)` .. `PPE`)
- **Held-Out Test Metrics (`n=36` across 6 held-out subjects):**
  - Accuracy: `0.6111` | Precision: `0.7857` | Recall / Sensitivity: `0.7333` | Specificity: `0.0000`
  - F1-Score: `0.7586` | ROC-AUC: `0.6056` | PR-AUC: `0.9158`
  - Confusion Matrix: `TN=0, FP=6, FN=8, TP=22`
  - Calibration: `Brier=0.2102`, `ECE=0.2075` -> **`is_calibrated = False`**
- **Top SHAP Drivers:** `PPE`, `spread1`, `spread2`, `MDVP:APQ`, `DFA`, `D2`
- **Known Limitations:** Because UCI 174 has only 8 healthy controls total, the participant-disjoint test set contains only 1 healthy speaker (`6` rows), causing specificity `0.0` at the 0.50 threshold. Strictly separated from raw audio workflows.

---

## Model Card 3: `voice_uci_470` (Workflow A2 — High-Dimensional UCI ID 470 Benchmark)
- **Version:** `voice-uci470-v1.0`
- **Selected Architecture:** `XGBoost`
- **Training Dataset:** UCI Parkinson's Disease Classification (ID 470, Sakar et al. 2019, CC BY 4.0)
- **Cohort Split:** 252 subjects (756 samples) -> Train 176 (`528`), Val 37 (`111`), Test 39 (`117`)
- **Input Schema:** 752 baseline, MFCC, wavelet, TQWT, and vocal fold features
- **Held-Out Test Metrics (`n=117`):**
  - Accuracy: `0.7778` | Precision: `0.8081` | Recall / Sensitivity: `0.9195` | Specificity: `0.3667`
  - F1-Score: `0.8602` | ROC-AUC: `0.7456` | PR-AUC: `0.8973`
  - Confusion Matrix: `TN=11, FP=19, FN=7, TP=80`
  - Calibration: `Brier=0.1907`, `ECE=0.1648` -> **`is_calibrated = False`**
- **Top SHAP Drivers:** `tqwt_kurtosisValue_dec_20`, `tqwt_entropy_log_dec_1`, `std_6th_delta_delta`, `tqwt_entropy_log_dec_33`

---

## Model Card 4: `handwriting` (Module B — Digitized Spiral & Tremor Classifier)
- **Version:** `handwriting-uci395-v1.0`
- **Selected Architecture:** `RandomForest`
- **Training Dataset:** UCI Parkinson Disease Spiral Drawings Using Digitized Graphics Tablet (ID 395, CC BY 4.0)
- **Cohort Split:** 77 subjects (186 spiral/circle trajectories) -> Train 53 (`124`), Val 11 (`27`), Test 13 (`35`)
- **Input Schema (31 features):** Exact runtime OpenCV geometric + trajectory kinematics + 3–12 Hz FFT tremor spectrum
- **Held-Out Test Metrics (`n=35`):**
  - Accuracy: `0.9143` | Precision: `0.9062` | Recall / Sensitivity: `1.0000` | Specificity: `0.5000`
  - F1-Score: `0.9508` | ROC-AUC: `1.0000` | PR-AUC: `1.0000`
  - Confusion Matrix: `TN=3, FP=3, FN=0, TP=29`
  - Calibration: `Brier=0.0361`, `ECE=0.0739` -> **`is_calibrated = True`**
- **Top SHAP Drivers:** `acceleration_std`, `acceleration_mean`, `img_solidity`, `spiral_regularity`, `spatial_irregularity`, `img_extent`, `radial_error_mean`
- **Known Limitations:** Imbalanced control cohort (`15` HC vs `62` PD); consumer mice/touchpads differ from Wacom clinical digitizers. Never infer disease diagnosis from handwriting alone.

---

## Model Card 5: `gait_vgrf` (Module C Offline Benchmark — VGRF Foot Force Sensors)
- **Version:** `gait-vgrf-physionet-v1.0`
- **Selected Architecture:** `LogisticRegression` (`C=0.1`, L2)
- **Training Dataset:** PhysioNet `gaitpdb` v1.0.0 (ODC-By v1.0)
- **Cohort Split:** 165 valid subjects (306 walks) -> Train 115 (`216`), Val 24 (`40`), Test 26 (`50`)
- **Input Schema (19 features):** 100 Hz VGRF stance ratios, double support, heel-toe ratio, stride CV, force symmetry, FFT cadence
- **Held-Out Test Metrics (`n=50`):**
  - Accuracy: `0.7400` | Precision: `0.8929` | Recall / Sensitivity: `0.7143` | Specificity: `0.8000`
  - F1-Score: `0.7937` | ROC-AUC: `0.8629` | PR-AUC: `0.9356`
  - Confusion Matrix: `TN=12, FP=3, FN=10, TP=25`
  - Calibration: `Brier=0.1569`, `ECE=0.1742` -> **`is_calibrated = False`**
- **Top SHAP Drivers:** `right_stance_ratio`, `double_support_ratio`, `left_heel_toe_ratio`, `left_stance_ratio`, `force_symmetry_index`
- **Known Limitations:** Applies ONLY to 16-sensor plantar force recordings, **never** to uncalibrated 2D monocular camera videos (`POST /api/v1/gait/analyze` runs MediaPipe pose feature extraction only).
