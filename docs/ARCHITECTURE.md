# NEUROTRACE X — System Architecture

**Tagline:** *Detect Patterns. Understand Movement. Track Change.*

NEUROTRACE X is a modular, privacy-first biomedical AI research prototype designed for multimodal Parkinson's disease movement and vocal pattern screening support. It separates signal capture, biomechanical feature extraction, ML inference/explainability, persistence, and presentation cleanly across layers.

## High-Level Architecture

```
+-------------------------------------------------------------------------+
|                       REACT + TYPESCRIPT FRONTEND                       |
|  Vite + Tailwind CSS + Recharts + HTML5 Canvas + MediaRecorder          |
|  Pages: Overview | Dashboard | Voice | Handwriting | Gait | Fusion |    |
|         History | Research & Models | Settings & Privacy                |
+------------------------------------+------------------------------------+
                                     | HTTPS / REST JSON + Multipart Uploads
                                     v
+-------------------------------------------------------------------------+
|                        FASTAPI REST BACKEND (/api/v1)                   |
|  - Pydantic Input Validation & Size/Extension/Traversal Guards          |
|  - Ephemeral Temp Storage (`secure_temp_file`, purged immediately)      |
|  - SQLAlchemy ORM (SQLite local default / PostgreSQL production)        |
|  - ReportLab PDF Assessment Report Engine                               |
+--------+--------------------+--------------------+----------------------+
         |                    |                    |
         v                    v                    v
+----------------+   +------------------+   +---------------------+
|   MODULE A     |   |    MODULE B      |   |      MODULE C       |
| Voice & Speech |   | Handwriting &    |   |   Gait & Movement   |
| - PyAV/SF dec. |   |   Tremor         |   | - OpenCV/PyAV dec.  |
| - 16kHz Mono   |   | - PointerEvents  |   | - MediaPipe Pose    |
| - Spectral NR  |   | - OpenCV contour |   |   Landmarker (33pt) |
| - Praat Jitter |   | - Spiral/Line fit|   | - Joint Angles/Sym. |
| - Shimmer/HNR  |   | - 3-12Hz FFT     |   | - FFT Cadence       |
| - MFCC 1..13   |   |                  |   | (No uncal. meters)  |
+--------+-------+   +--------+---------+   +----------+----------+
         |                    |                        |
         +--------------------+------------------------+
                              |
                              v
+-------------------------------------------------------------------------+
|                 ML INFERENCE, SHAP & GATED FUSION LAYER                 |
|  - Independent Joblib Pipelines (Imputer -> StandardScaler -> Clf)      |
|  - Strict Schema Alignment & Local Per-Sample SHAP Explanations         |
|  - Gated Late Fusion: Executes ONLY if participant-matched training     |
|    data is verified; otherwise withholds combined score honestly        |
+-------------------------------------------------------------------------+
```

## Key Architectural Principles

1. **Strict Workflow Isolation:**
   - **Voice Workflow A (UCI Tabular)** and **Voice Workflow B (Raw WAV Audio)** execute separate feature extractors, schemas, and Joblib model bundles. Tabular-trained models are never applied to raw audio inputs or misrepresented as audio models.
   - **Gait Video Pose (MediaPipe)** and **Gait VGRF Sensors (PhysioNet)** are separated: 2D monocular camera clips output normalized angular kinematics and cadence without claiming uncalibrated stride length (meters) or speed (m/s) or applying VGRF insole classifiers to camera coordinates.
2. **Leakage-Free ML Training:**
   - Splitting occurs strictly at the **participant ID** level via `GroupShuffleSplit` and `StratifiedGroupKFold`.
   - Imputation, scaling, and SMOTE oversampling sit inside `imblearn.pipeline.Pipeline` training folds only.
3. **Scientific Honesty in Multimodal Fusion:**
   - Because public datasets for Voice, Handwriting, and Gait come from distinct cohorts without shared participant IDs, the runtime `FusionEngine` explicitly returns `fusion_status="unavailable"` with a clear explanation rather than fabricating combined risk scores.
4. **Privacy-by-Design (DPDP Aligned):**
   - Raw audio/video uploads are processed in memory-bounded temporary files and immediately deleted via context-managed `finally` cleanup (`RETAIN_RAW_RECORDINGS=false` by default).
   - Pseudonymized participant identifiers (`subject_code`), explicit consent tracking, and cascading deletion (`DELETE /api/v1/users/{subject_code}/data`) are built into the schema.
