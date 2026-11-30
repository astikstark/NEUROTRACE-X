# NEUROTRACE X — Patent & Technical Novelty Research Investigation

> **Notice:** This document provides preliminary technical and prior-art research for engineering scoping. It does **not** constitute legal advice or a formal patentability opinion; professional IP counsel and comprehensive patent database searches (WIPO, USPTO, Indian Patent Office InPASS) are required prior to any patent filing.

## 1. Problem Statement
Existing consumer and research Parkinson's screening tools typically suffer from three structural weaknesses:
1. **Unverified Cross-Cohort Fusion:** Combining separately trained voice, handwriting, and gait classifiers via ad-hoc averaging produces statistically invalid probabilities and hides modality noise.
2. **Lack of Personal Baselines:** Cross-sectional screening thresholds miss subtle intra-individual drift caused by recording quality differences, microphone distance, or motor fluctuations.
3. **Uncalibrated & Unexplainable Outputs:** Returning black-box risk scores without distinguishing physical signal variation from model prediction variance or hardware artifacts risks misinterpretation.

## 2. Investigated Technical Contributions

| Area | Proposed Mechanism in NEUROTRACE X | Problem Solved |
|---|---|---|
| **1. Personalised Movement Baseline Estimation** | Anchors early high-quality biomarker snapshots (`baseline_delta` per modality) and separates physical biomarker change from model score variance. | Reduces false progression alarms driven by inter-subject variation. |
| **2. Reliability-Aware Multimodal Fusion** | Meta-feature encoding `[prob, quality_norm, availability_mask]` gated strictly on verified participant-matched training data (`FusionEngine`). | Prevents degraded recordings or missing modalities from distorting combined estimates. |
| **3. Missing-Modality Handling** | Explicit binary availability vector + neutral imputation inside the stacking meta-classifier, plus honest UI/API withholding when matched data is absent. | Allows partial-modality sessions (e.g., voice + drawing without gait) without pipeline breakage or fabrication. |
| **4. Longitudinal Movement Analysis** | Dual-track time series plotting signal quality alongside physical biomarker deltas (`jitter_local_pct`, `spiral_regularity`, `knee_symmetry_index`). | Highlights measurement-quality confounders over repeated home sessions. |
| **5. Noise-Resistant Micro-Tremor Extraction** | Irregular pointer-timestamp resampling to a uniform 100 Hz grid + Hann-windowed FFT decomposing 3–7 Hz (Parkinsonian band) vs 7–12 Hz power alongside OpenCV contour residuals. | Handles variable browser/touchscreen sampling intervals cleanly. |
| **6. Smartphone/Browser Multimodal Acquisition** | Browser-native WebM/Opus audio decoding (PyAV) + PointerEvents kinematics + MediaPipe PoseLandmarker with explicit rejection of uncalibrated 2D metric claims. | Avoids specialized clinical hardware dependency while respecting geometric limits. |
| **7. Explainable Movement Assessment** | Unified local SHAP attribution across tabular/signal features combined with visual overlays (spiral tremor heatmap, pose skeleton) and ReportLab PDF synthesis. | Supports transparent human-in-the-loop researcher review. |

## 3. Prior-Art Search Terms & Related Research
- **Search Queries:**
  - `"Parkinson's disease" AND ("multimodal fusion" OR "late fusion") AND ("voice" AND "handwriting" AND "gait")`
  - `"missing modality" AND "reliability-aware" AND "neurodegenerative screening"`
  - `"spiral drawing" AND "tremor frequency" AND "pointer events" AND "FFT"`
  - `"longitudinal baseline" AND "Parkinson" AND ("jitter" OR "pose estimation")`
- **Related Literature Context:**
  - Little et al. (2007/2009) — Acoustic dysphonia measures (PPE, RPDE, DFA) for Parkinson's speech.
  - Sakar et al. (2019) — Tunable Q-factor wavelet transform (TQWT) speech classification.
  - Isenkul et al. (2014) — Improved spiral test using digitized graphics tablet (Static/Dynamic spirals).
  - Hausdorff et al. (2007) — Gait rhythmicity and VGRF stride-interval variability (`gaitpdb`).
  - Recent multimodal PD studies commonly evaluate synchronized smartphone tasks, though few enforce formal calibration gating and measurement-quality weighting against longitudinal baseline drift.

## 4. Experiments Required to Validate Novelty Claims
1. **Participant-Matched Tri-Modal Data Collection:** Prospective IRB-approved cohort recording Voice, Digitized Spiral, and Side/Frontal Walking Video from the same participants longitudinally (`N >= 150` across multiple visits).
2. **Ablation Study:** Compare naive equal-weight late fusion vs reliability-aware `[prob, quality, mask]` stacking under controlled synthetic noise (low SNR audio, sparse drawing points, partial occlusion).
3. **Longitudinal Calibration Study:** Measure false-positive drift rate with and without personal baseline anchoring and signal-quality gating.

## 5. Indian Patent Eligibility Considerations (Section 3, Patents Act, 1970)
- **Section 3(i) (Diagnostic Methods):** Methods of diagnosis/treatment practiced on the human body are excluded in India. Claims must therefore be framed strictly around **computer-implemented signal-processing systems, pre-screening data-quality gating apparatus, and technical signal-acquisition/calibration pipelines** rather than diagnostic methods per se.
- **Section 3(k) (Algorithms / Computer Programmes per se):** Software claims require demonstrable **technical effect** (e.g., noise-adaptive spectral gating, irregular-timestamp signal resampling for hardware-agnostic 3–7 Hz oscillation extraction, or memory-ephemeral privacy-preserving media processing pipelines) tied to concrete signal-processing apparatus rather than abstract business/mathematical rules.
