# Dataset Sources & Provenance Audit

All datasets used in NEUROTRACE X are authentic, open-access biomedical research datasets downloaded programmatically via `ml/data/download_datasets.py`. No synthetic patient clinical data is used for training or reported as experimental results.

## 1. Voice & Speech Datasets

### 1.1 UCI Parkinson's Dataset (ID 174 — Little et al.)
- **Source:** [https://archive.ics.uci.edu/dataset/174/parkinsons](https://archive.ics.uci.edu/dataset/174/parkinsons)
- **License:** CC BY 4.0
- **Participants:** 31–32 unique speaker IDs derived from `name` (`phon_R01_Sxx`)
- **Samples:** 195 sustained vowel phonations
- **Features & Labels:** 22 pre-extracted biomedical acoustic features (`MDVP:Fo(Hz)`, Jitter, Shimmer, NHR, HNR, RPDE, DFA, spread1, spread2, D2, PPE); binary `status` (`1 = PD: 147`, `0 = Control: 48`)
- **Missing Values:** 0
- **Research Limitations:**
  - Contains **pre-extracted acoustic features only**, not raw `.wav` audio.
  - Strong class imbalance (~75.4% PD) and small participant count (`n = 32`), creating high participant-level holdout variance when split without overlap.

### 1.2 UCI Parkinson's Disease Classification (ID 470 — Sakar et al., 2019)
- **Source:** [https://archive.ics.uci.edu/dataset/470/parkinson+s+disease+classification](https://archive.ics.uci.edu/dataset/470/parkinson+s+disease+classification)
- **License:** CC BY 4.0
- **Participants:** 252 subjects (188 PD, 64 Healthy Controls)
- **Samples:** 756 instances (3 sustained phonation repetitions per participant)
- **Features & Labels:** 752 numeric baseline, MFCC, wavelet, TQWT, and vocal fold features (`gender` excluded from acoustic predictor schema); binary `class` (`1 = PD: 564`, `0 = Control: 192`)
- **Missing Values:** 0
- **Research Limitations:** Pre-extracted feature matrix only; high dimensionality (`p = 752` vs `n_subj = 252`) requires careful scaling and regularization.

### 1.3 Figshare Voice Samples for Patients with PD & Healthy Controls (23849127)
- **Source:** [https://doi.org/10.6084/m9.figshare.23849127](https://doi.org/10.6084/m9.figshare.23849127)
- **License:** CC BY 4.0
- **Participants / Samples:** 81 raw uncompressed `.wav` sustained vowel `/a/` recordings (40 PD, 41 Healthy Controls) + `Demographics_age_sex.xlsx`
- **Missing Values:** 0 in audio waveforms
- **Research Limitations:** Modest cohort size (81 recordings) and controlled telephone/clinic capture conditions; consumer microphone noise and room reverberation can shift spectral and perturbation estimates.

---

## 2. Handwriting & Spiral Drawing Datasets

### 2.1 UCI Parkinson Disease Spiral Drawings Using Digitized Graphics Tablet (ID 395)
- **Source:** [https://archive.ics.uci.edu/dataset/395/parkinson+disease+spiral+drawings+using+digitized+graphics+tablet](https://archive.ics.uci.edu/dataset/395/parkinson+disease+spiral+drawings+using+digitized+graphics+tablet)
- **License:** CC BY 4.0
- **Participants:** 77 individuals (62 PD across `hw_dataset/parkinson` and `new_dataset/parkinson`, 15 Healthy Controls in `hw_dataset/control`)
- **Samples:** 186 valid spiral/circle test segments extracted across Static Spiral (Test ID 0), Dynamic Spiral (Test ID 1), and Circular Motion (Test ID 2). Two degenerate recordings (`P_05060004.txt`, `P_27110001.txt`) with `<15 px` path length were excluded cleanly by validation checks.
- **Format:** Semicolon-delimited `(X, Y, Z, Pressure, GripAngle, Timestamp, Test ID)` time series
- **Research Limitations:** Imbalanced control cohort (15 HC vs 62 PD); digitized Wacom clinical tablet dynamics differ from consumer browser mouse/touch sampling rates.

### 2.2 GitHub Parkinson-SpiralDrawing Image Collection (HandPD / Spiral Mirror)
- **Source:** [https://github.com/seensiravit/Parkinson-SpiralDrawing](https://github.com/seensiravit/Parkinson-SpiralDrawing)
- **License:** MIT (repository wrapper; underlying HandPD academic research images)
- **Samples:** 447 static spiral/meander images (`PNG/JPG`) downloaded in `datasets/handwriting/spiral_images/` for offline image-pipeline inspection and comparative EDA.

---

## 3. Gait & Movement Datasets

### 3.1 PhysioNet Gait in Parkinson's Disease Database (`gaitpdb` v1.0.0)
- **Source:** [https://physionet.org/content/gaitpdb/1.0.0/](https://physionet.org/content/gaitpdb/1.0.0/)
- **License:** Open Data Commons Attribution License v1.0 (ODC-By v1.0)
- **Participants:** 165–166 individuals (93 PD patients, 73 Healthy Controls) documented in `demographics.xls`
- **Samples:** 306 multichannel 100 Hz Vertical Ground Reaction Force (VGRF) insole trials (`214` PD trials, `92` Control trials; ~2 minutes per walk, 19 columns: time + 8 left foot sensors + 8 right foot sensors + total L/R force)
- **Missing Values:** 0 in VGRF time-series trials (`Speed_01` has partial NaNs in demographics metadata only)
- **Research Limitations:**
  - Measures **plantar vertical ground reaction force**, NOT 2D RGB camera video keypoints.
  - Therefore, the `gait_vgrf` classifier is strictly isolated from the MediaPipe 2D walking-video endpoint (`POST /api/v1/gait/analyze`), which performs genuine biomechanical pose feature extraction without fabricating clinical scores from incompatible force-sensor models.

---

## 4. Multimodal Fusion Cohort Limitation

None of the open-access datasets above share participant identifiers across Voice, Handwriting, and Gait. Consequently:
- No participant-matched tri-modal training dataset is publicly available without controlled clinical Data Use Agreements (e.g., PPMI / mPower).
- **NEUROTRACE X** implements the complete out-of-fold late-fusion stacking pipeline (`ml/training/train_fusion.py`), verifies it via controlled unit tests, and **withholds combined fusion predictions at runtime** until genuine participant-matched tri-modal data is provided.
