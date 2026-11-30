# NEUROTRACE X — REST API Documentation (`/api/v1`)

Base URL (local development): `http://127.0.0.1:8000/api/v1`
Interactive OpenAPI / Swagger Docs: `http://127.0.0.1:8000/docs`

## System & Model Endpoints

### `GET /api/v1/health`
Returns database connectivity status, loaded ML artifact flags, version, and uptime seconds.

### `GET /api/v1/models/status`
Lists active models from `model_registry` with test metrics, calibration metrics, dataset provenance, feature counts, and the multimodal fusion cohort policy.

### `GET /api/v1/dashboard/summary?subject_code={optional}`
Returns total assessment counts, modality breakdown, mean signal quality, longitudinal trend points, personal baseline summary, and recent assessments.

---

## Modality Analysis Endpoints

### `POST /api/v1/voice/analyze` (Workflow B: Raw Audio)
- **Content-Type:** `multipart/form-data`
- **Fields:** `file` (`WAV`, `MP3`, `FLAC`, `M4A`, `OGG`, `WEBM`, max 50 MB), `subject_code` (2–48 `[A-Za-z0-9_-]`), optional `notes`.
- **Pipeline:** Decodes to mono 16 kHz -> silence & SNR check -> STFT spectral gating -> Praat/Parselmouth + SciPy/NumPy extraction -> `voice_raw` prediction + SHAP explanation -> temp file deleted immediately.
- **Errors:** `400` (empty/path traversal), `413` (>50 MB), `415` (unsupported extension), `422` (corrupted/silent/short audio).

### `POST /api/v1/voice/analyze-tabular` (Workflow A: UCI Tabular Features)
- **Content-Type:** `application/json`
- **Body:** `{ "subject_code": "...", "features": { "MDVP:Fo(Hz)": 119.99, ... }, "notes": "..." }`
- **Note:** Strictly isolated from raw-audio models.

### `POST /api/v1/handwriting/analyze` (Module B)
- **Content-Type:** `application/json`
- **Body:** `{ "subject_code": "...", "task_type": "spiral|line|circle|freehand", "canvas_width": 440, "canvas_height": 440, "points": [{ "x": 220, "y": 220, "t": 0, "event": "down", "pressure": 0.6 }] }`
- **Response:** Extracted kinematic/geometric/FFT features, base64 OpenCV processed visualization PNG, spectrum summary bins, ML prediction & SHAP attribution.

### `POST /api/v1/gait/analyze` (Module C)
- **Content-Type:** `multipart/form-data`
- **Fields:** `file` (`MP4`, `MOV`, `AVI`, `MKV`, `WEBM`, max 50 MB), `subject_code`, optional `notes`.
- **Response:** MediaPipe PoseLandmarker kinematics, bilateral knee timeline, base64 skeleton overlay PNG, calibration note (explicitly withholding uncalibrated spatial stride/speed), and `feature_extraction_only` prediction status.

### `POST /api/v1/fusion/analyze` (Multimodal Coordinator)
- **Content-Type:** `application/json`
- **Body:** `{ "subject_code": "...", "voice_assessment_id": "...", "handwriting_assessment_id": "...", "gait_assessment_id": "..." }`
- **Behavior:** Returns independent modality outputs side-by-side. Returns `fusion_status: "unavailable"` and `combined_score: null` when no participant-matched multimodal fusion artifact is loaded.

---

## History, PDF Reports & Privacy Endpoints

- `GET /api/v1/assessments?subject_code=&assessment_type=&date_from=&date_to=&limit=&offset=`
- `GET /api/v1/assessments/{assessment_id}`
- `DELETE /api/v1/assessments/{assessment_id}`
- `GET /api/v1/assessments/{assessment_id}/report` -> Downloads `application/pdf`
- `GET /api/v1/assessments/{assessment_id}/export` -> Downloads structured JSON snapshot
- `GET /api/v1/history/trends?subject_code=`
- `GET /api/v1/consent/{subject_code}`
- `POST /api/v1/consent`
- `DELETE /api/v1/users/{subject_code}/data` -> Cascading DPDP erasure of all participant records

---

## Administrator ML Model Lifecycle Endpoints

### `GET /api/v1/admin/models/lifecycle`
Returns governance policy flags, active workflow pointers, per-workflow input quality & drift health rollups (`workflow_health`), all immutable versions in `model_registry` (with independent gate summaries and side-by-side comparison metrics), recent `ModelMonitoringEvent` telemetry, and the `ModelLifecycleAudit` log.

### `POST /api/v1/admin/models/retrain`
- **Content-Type:** `multipart/form-data`
- **Fields:** `file` (`.csv` containing `participant_id`, binary ground-truth `label` in `{0, 1}`, and matching workflow schema columns), `workflow_name` (`voice_uci`, `voice_uci_470`, `voice_raw`, `handwriting`, `gait_vgrf`), `new_version`, `dataset_version`, `dataset_source`, `consent_verified` (`true` required), `ground_truth_verified` (`true` required), `initiated_by`, optional `notes`.
- **Safeguards:** Rejects (`422`) when `consent_verified` or `ground_truth_verified` is false, when any `participant_id` overlaps `independent_test_set.joblib`, or when cohort size/classes are insufficient. Evaluates candidate vs active model on `independent_test_set.joblib` and saves as `pending_review` or `rejected_failed_gate` without modifying the live active model.

### `POST /api/v1/admin/models/{workflow_name}/approve/{version}`
- **Content-Type:** `application/json` (optional `{ "actor": "neuro-admin" }`)
- **Behavior:** Promotes a gate-passing `pending_review` candidate to `approved_active`, updates `active_pointer.json`, reloads `ModelManager` in memory, retires prior active version to `retired_previous`, and records an audit entry. Returns `422` if the version failed evaluation gates.

### `POST /api/v1/admin/models/{workflow_name}/rollback/{version}`
- **Content-Type:** `application/json` (optional `{ "actor": "neuro-admin", "reason": "..." }`)
- **Behavior:** Deterministically restores a previously validated version to `approved_active`, updates `active_pointer.json`, reloads `ModelManager`, marks the prior active version as `rolled_back`, and logs the rollback event.
