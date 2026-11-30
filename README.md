# NEUROTRACE X

**Multimodal AI-Based Parkinson's Disease Screening and Neurological Movement Assessment Platform**  
*Detect Patterns. Understand Movement. Track Change.*

> **Medical Disclaimer:** NEUROTRACE X is a non-clinical biomedical AI research and screening-support prototype. It does **not** independently diagnose Parkinson's disease, establish clinical disease progression, or replace neurological examination by a qualified clinician.

---

## Core Capabilities

1. **Module A — Voice & Speech Analysis**
   - Browser microphone recording (`MediaRecorder`), playback, re-recording, and multi-format upload (`WAV`, `MP3`, `FLAC`, `M4A`, `OGG`, `WEBM`).
   - 16 kHz mono resampling, silence detection, spectral-gating noise reduction, SNR/clipping quality assessment, Praat/Parselmouth perturbation biomarkers (F0, Jitter, Shimmer, HNR, NHR, Intensity, PPE), and pure NumPy/SciPy spectral + MFCC 1–13 features.
   - Explicit separation between **Workflow A (UCI Tabular Descriptors)** and **Workflow B (Raw Audio WAV Analysis)**.
2. **Module B — Handwriting & Micro-Tremor Analysis**
   - Pointer-event HTML5 canvas supporting mouse, touch, and stylus (`x, y, t, event, pressure`) across Archimedean Spiral, Straight Line, Circle, and Freehand patterns.
   - OpenCV contour/normalization pipeline + kinematic velocity/acceleration/jerk + 3–12 Hz FFT tremor decomposition.
3. **Module C — Gait & Pose Movement Analysis**
   - Multi-format walking video analysis using OpenCV + MediaPipe `PoseLandmarker` (33 landmarks), extracting bilateral knee/hip ROM, left-right symmetry, FFT cadence, and skeleton overlay visualization.
   - Scientifically guarded: never reports uncalibrated stride length (m) or walking speed (m/s) from monocular 2D video, and keeps PhysioNet VGRF sensor models isolated from video pose extraction.
4. **Gated Multimodal Fusion & Longitudinal Baselines**
   - Out-of-fold late fusion (`LogisticRegression`, `RandomForest`, `XGBoost` + reliability weighting + missing-modality masking) strictly gated on participant-matched cohort verification; withholds combined predictions when public cohorts are unmatched.
   - Personal movement baseline deltas, PDF assessment reports (ReportLab), JSON export, explicit DPDP consent tracking, and cascading data deletion.
5. **ML Model Lifecycle & Governance Management**
   - Immutable versioned model bundles (`active_pointer.json` + `versions/`), inference-only live scoring (no auto-retraining per assessment), continuous input quality and feature-drift monitoring (`ModelMonitoringEvent`), consent- and ground-truth-gated manual retraining against independent held-out test splits, explicit human promotion approval, and deterministic rollback via the **Model Lifecycle** Admin Console (`/models`).

---

## Local Installation & Quick Start

### 1. Backend Setup (Python 3.12 / 3.13)
```bash
cd NEUROTRACE-X
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install --upgrade pip
pip install -r backend/requirements.txt
cp backend/.env.example backend/.env
```

### 2. Acquire Open-Access Datasets & Train Models
```bash
python ml/data/download_datasets.py
python scripts/train_all.py
```

### 3. Frontend Setup (Node.js 20+)
```bash
cd frontend
npm install
cp .env.example .env
npm run build
```

### 4. Run Full-Stack Locally
```bash
python scripts/run_dev.py
```
- Frontend UI: `http://127.0.0.1:5173`
- FastAPI Backend & Swagger Docs: `http://127.0.0.1:8000/docs`

### 5. Run Automated Verification Suite
```bash
pytest -v tests/
```

---

## Deployment Notes (Vercel Services Beta + Neon Postgres)
- **Unified Full-Stack on Vercel:** Configured via [vercel.json](vercel.json) (`Vercel Services`, Beta) + [Dockerfile.vercel](Dockerfile.vercel) + [.vercelignore](.vercelignore):
  - `frontend`: Vite React SPA served cleanly on `/` with client-side SPA rewrites and same-origin `/api/v1` resolution.
  - `backend`: FastAPI + Python ML container image (`python:3.12-slim-bookworm` + `ffmpeg`, `libsndfile1`, `libgl1`, `libglib2.0-0`) serving `/api/*`, `/docs`, and `/openapi.json` on Fluid Compute (`300s` default timeout).
  - **Database:** Provisioned **Neon Postgres** via Vercel Marketplace (`DATABASE_URL`), preserving assessments, baselines, `model_registry`, monitoring telemetry, and audit logs across container scale-to-zero.
  - **Vercel Platform Constraint:** Vercel Functions enforce a `4.5 MB` request/response body cap (`413 FUNCTION_PAYLOAD_TOO_LARGE`); large training datasets/CSVs (`>4.5 MB`) or multi-minute walking videos should run locally (`scripts/run_dev.py`) or use direct Vercel Blob uploads. See [docker-compose.yml](docker-compose.yml) for self-hosted container deployment.

---

## Documentation Index
- [System Architecture](docs/ARCHITECTURE.md)
- [Dataset Provenance](docs/DATASET_SOURCES.md)
- [ML Pipeline & Leakage Prevention](docs/ML_PIPELINE.md)
- [ML Model Lifecycle & Governance](docs/MODEL_LIFECYCLE.md)
- [Model Cards & Metrics](docs/MODEL_CARDS.md)
- [API Documentation](docs/API_DOCUMENTATION.md)
- [Privacy & DPDP Compliance](docs/PRIVACY.md)
- [Patent & Technical Novelty Research](docs/PATENT_RESEARCH.md)
- [Testing & Verification Report](docs/TESTING_REPORT.md)
