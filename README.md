# NEUROTRACE X

A multimodal Parkinson's disease screening and neurological movement analysis prototype combining voice, handwriting, and gait pipelines.

> **Medical Disclaimer:** NEUROTRACE X is a non-clinical research prototype. It does **not** diagnose Parkinson's disease, measure clinical disease progression, or replace evaluation by a qualified clinician.

## Modules

1. **Voice & Speech Analysis**
   - Browser microphone recording (`MediaRecorder`), playback, re-recording, and file upload (`WAV`, `MP3`, `FLAC`, `M4A`, `OGG`, `WEBM`).
   - 16 kHz mono resampling, silence detection, spectral-gating noise reduction, SNR/clipping checks, Praat/Parselmouth features (F0, Jitter, Shimmer, HNR, NHR, Intensity, PPE), and NumPy/SciPy spectral + MFCC 1-13 features.
   - Separates **Workflow A (UCI Tabular Descriptors)** and **Workflow B (Raw Audio WAV Analysis)**.
2. **Handwriting & Micro-Tremor Analysis**
   - Pointer-event HTML5 canvas supporting mouse, touch, and stylus (`x, y, t, event, pressure`) for Archimedean Spiral, Straight Line, Circle, and Freehand tasks.
   - OpenCV contour normalization, velocity/acceleration/jerk kinematics, and 3-12 Hz FFT tremor decomposition.
3. **Gait & Pose Movement Analysis**
   - Walking video analysis using OpenCV and MediaPipe `PoseLandmarker` (33 landmarks) to extract knee/hip ROM, left-right symmetry, FFT cadence, and a skeleton overlay preview.
   - Does not report uncalibrated stride length (m) or walking speed (m/s) from 2D video, and keeps PhysioNet VGRF sensor models separate from video pose extraction.
4. **Gated Multimodal Fusion & Baselines**
   - Out-of-fold late fusion (`LogisticRegression`, `RandomForest`, `XGBoost` with reliability weighting and missing-modality masking), gated on participant-matched cohort verification; withholds combined predictions when public cohorts are unmatched.
   - Personal baseline deltas, PDF assessment reports (ReportLab), JSON export, DPDP consent tracking, and cascading deletion.
5. **Model Lifecycle & Drift Monitoring**
   - Versioned model bundles (`active_pointer.json` + `versions/`), inference-only scoring (no per-assessment auto-retraining), input quality and drift logging (`ModelMonitoringEvent`), consent- and label-gated retraining against held-out test splits, manual promotion approval, and rollback via the **Model Lifecycle** page (`/models`).

## Local Setup

### 1. Backend (Python 3.12 / 3.13)
```bash
cd NEUROTRACE-X
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install --upgrade pip
pip install -r backend/requirements.txt
cp backend/.env.example backend/.env
```

### 2. Datasets & Training
```bash
python ml/data/download_datasets.py
python scripts/train_all.py
```

### 3. Frontend (Node.js 20+)
```bash
cd frontend
npm install
cp .env.example .env
npm run build
```

### 4. Run Locally
```bash
python scripts/run_dev.py
```
- Frontend UI: `http://127.0.0.1:5173`
- FastAPI Backend & Swagger Docs: `http://127.0.0.1:8000/docs`

### 5. Run Tests
```bash
pytest -v tests/
```

## Deployment Notes (Vercel + Neon Postgres)
- Configured in [vercel.json](vercel.json), [Dockerfile.vercel](Dockerfile.vercel), and [.vercelignore](.vercelignore):
  - `frontend`: Vite React SPA served on `/` with SPA rewrites and `/api/v1` routing.
  - `backend`: FastAPI + Python ML container (`python:3.12-slim-bookworm` with `ffmpeg`, `libsndfile1`, `libgl1`, `libglib2.0-0`) serving `/api/*`, `/docs`, and `/openapi.json` (`300s` default timeout).
  - **Database:** Neon Postgres (`DATABASE_URL`) stores assessments, baselines, `model_registry`, monitoring events, and audit logs across container restarts.
  - **Payload Limit:** Vercel Functions enforce a `4.5 MB` request/response body cap (`413 FUNCTION_PAYLOAD_TOO_LARGE`). Larger CSVs or multi-minute videos should be run locally (`scripts/run_dev.py`) or uploaded via Vercel Blob. See [docker-compose.yml](docker-compose.yml) for self-hosted Docker deployment.

## Documentation
- [System Architecture](docs/ARCHITECTURE.md)
- [Dataset Provenance](docs/DATASET_SOURCES.md)
- [ML Pipeline & Leakage Prevention](docs/ML_PIPELINE.md)
- [ML Model Lifecycle & Governance](docs/MODEL_LIFECYCLE.md)
- [Model Cards & Metrics](docs/MODEL_CARDS.md)
- [API Documentation](docs/API_DOCUMENTATION.md)
- [Privacy & DPDP Compliance](docs/PRIVACY.md)
- [Patent & Technical Novelty Research](docs/PATENT_RESEARCH.md)
- [Testing & Verification Report](docs/TESTING_REPORT.md)
