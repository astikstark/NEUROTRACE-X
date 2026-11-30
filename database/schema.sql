-- NEUROTRACE X Relational Database Schema
-- Compatible with SQLite (local default) and PostgreSQL (production deployment)
-- Privacy-by-design: raw audio/video medical recordings are NOT retained by default.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    subject_code TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL DEFAULT 'Research Participant',
    age_band TEXT,
    notes TEXT,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP),
    updated_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP)
);

CREATE INDEX IF NOT EXISTS idx_users_subject_code ON users(subject_code);

CREATE TABLE IF NOT EXISTS consent_records (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    consent_version TEXT NOT NULL DEFAULT 'v1.0-dpdp-research',
    accepted INTEGER NOT NULL CHECK (accepted IN (0, 1)),
    retain_raw_recordings INTEGER NOT NULL DEFAULT 0 CHECK (retain_raw_recordings IN (0, 1)),
    dpdp_notice_acknowledged INTEGER NOT NULL DEFAULT 1 CHECK (dpdp_notice_acknowledged IN (0, 1)),
    purpose_scope TEXT NOT NULL DEFAULT 'non_clinical_biomedical_research_screening',
    consented_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP),
    revoked_at TEXT,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_consent_user_id ON consent_records(user_id);

CREATE TABLE IF NOT EXISTS assessments (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    assessment_type TEXT NOT NULL CHECK (assessment_type IN ('voice', 'handwriting', 'gait', 'multimodal')),
    status TEXT NOT NULL DEFAULT 'completed' CHECK (status IN ('pending', 'completed', 'partial', 'failed')),
    notes TEXT,
    voice_available INTEGER NOT NULL DEFAULT 0,
    handwriting_available INTEGER NOT NULL DEFAULT 0,
    gait_available INTEGER NOT NULL DEFAULT 0,
    fusion_available INTEGER NOT NULL DEFAULT 0,
    overall_quality_score REAL,
    created_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP),
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_assessments_user_created ON assessments(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_assessments_type ON assessments(assessment_type);

CREATE TABLE IF NOT EXISTS voice_results (
    id TEXT PRIMARY KEY,
    assessment_id TEXT NOT NULL UNIQUE,
    workflow_type TEXT NOT NULL CHECK (workflow_type IN ('raw_audio', 'tabular_uci')),
    audio_duration_sec REAL,
    sample_rate_hz INTEGER,
    quality_score REAL NOT NULL,
    quality_status TEXT NOT NULL,
    silence_ratio REAL,
    snr_db REAL,
    extracted_features_json TEXT NOT NULL,
    model_name TEXT,
    model_version TEXT,
    raw_score REAL,
    calibrated_probability REAL,
    is_calibrated INTEGER NOT NULL DEFAULT 0,
    classification_label TEXT,
    shap_explanation_json TEXT,
    warnings_json TEXT,
    processing_ms REAL,
    created_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP),
    FOREIGN KEY (assessment_id) REFERENCES assessments(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_voice_assessment ON voice_results(assessment_id);

CREATE TABLE IF NOT EXISTS handwriting_results (
    id TEXT PRIMARY KEY,
    assessment_id TEXT NOT NULL UNIQUE,
    task_type TEXT NOT NULL CHECK (task_type IN ('spiral', 'line', 'circle', 'freehand')),
    stroke_count INTEGER NOT NULL DEFAULT 0,
    point_count INTEGER NOT NULL DEFAULT 0,
    duration_sec REAL,
    quality_score REAL NOT NULL,
    quality_status TEXT NOT NULL,
    extracted_features_json TEXT NOT NULL,
    model_name TEXT,
    model_version TEXT,
    raw_score REAL,
    calibrated_probability REAL,
    is_calibrated INTEGER NOT NULL DEFAULT 0,
    classification_label TEXT,
    shap_explanation_json TEXT,
    processed_preview_b64 TEXT,
    warnings_json TEXT,
    processing_ms REAL,
    created_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP),
    FOREIGN KEY (assessment_id) REFERENCES assessments(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_handwriting_assessment ON handwriting_results(assessment_id);

CREATE TABLE IF NOT EXISTS gait_results (
    id TEXT PRIMARY KEY,
    assessment_id TEXT NOT NULL UNIQUE,
    source_type TEXT NOT NULL CHECK (source_type IN ('video_pose', 'sensor_vgrf')),
    duration_sec REAL,
    fps REAL,
    frames_processed INTEGER NOT NULL DEFAULT 0,
    pose_detection_rate REAL,
    quality_score REAL NOT NULL,
    quality_status TEXT NOT NULL,
    extracted_features_json TEXT NOT NULL,
    timeline_json TEXT,
    model_name TEXT,
    model_version TEXT,
    raw_score REAL,
    calibrated_probability REAL,
    is_calibrated INTEGER NOT NULL DEFAULT 0,
    classification_label TEXT,
    shap_explanation_json TEXT,
    warnings_json TEXT,
    processing_ms REAL,
    created_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP),
    FOREIGN KEY (assessment_id) REFERENCES assessments(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_gait_assessment ON gait_results(assessment_id);

CREATE TABLE IF NOT EXISTS fusion_results (
    id TEXT PRIMARY KEY,
    assessment_id TEXT NOT NULL UNIQUE,
    fusion_status TEXT NOT NULL CHECK (fusion_status IN ('available', 'unavailable')),
    fusion_strategy TEXT NOT NULL,
    unavailable_reason TEXT,
    modalities_used_json TEXT NOT NULL,
    modality_weights_json TEXT,
    combined_score REAL,
    calibrated_probability REAL,
    is_calibrated INTEGER NOT NULL DEFAULT 0,
    classification_label TEXT,
    reliability_index REAL,
    model_version TEXT,
    explanation_json TEXT,
    created_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP),
    FOREIGN KEY (assessment_id) REFERENCES assessments(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_fusion_assessment ON fusion_results(assessment_id);

CREATE TABLE IF NOT EXISTS model_registry (
    id TEXT PRIMARY KEY,
    modality TEXT NOT NULL CHECK (modality IN ('voice', 'handwriting', 'gait', 'fusion')),
    workflow_name TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    dataset_source TEXT NOT NULL,
    dataset_version TEXT NOT NULL DEFAULT 'v1.0',
    artifact_path TEXT NOT NULL,
    feature_schema_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    calibration_metrics_json TEXT,
    is_calibrated INTEGER NOT NULL DEFAULT 0,
    is_active INTEGER NOT NULL DEFAULT 1,
    approval_status TEXT NOT NULL DEFAULT 'approved_active',
    approved_by TEXT,
    approved_at TEXT,
    parent_version TEXT,
    passed_gates INTEGER NOT NULL DEFAULT 1,
    gate_summary_json TEXT,
    comparison_metrics_json TEXT,
    feature_baselines_json TEXT,
    trained_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP),
    notes TEXT
);

CREATE INDEX IF NOT EXISTS idx_model_registry_modality_active ON model_registry(modality, is_active);
CREATE INDEX IF NOT EXISTS idx_model_registry_workflow_ver ON model_registry(workflow_name, model_version);

CREATE TABLE IF NOT EXISTS model_monitoring_events (
    id TEXT PRIMARY KEY,
    workflow_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    assessment_id TEXT,
    input_quality_score REAL NOT NULL,
    missing_feature_ratio REAL NOT NULL DEFAULT 0.0,
    drift_score REAL NOT NULL DEFAULT 0.0,
    out_of_range_ratio REAL NOT NULL DEFAULT 0.0,
    prediction_score REAL,
    drift_flagged INTEGER NOT NULL DEFAULT 0,
    degradation_flagged INTEGER NOT NULL DEFAULT 0,
    flag_reason TEXT,
    top_drifted_features_json TEXT,
    created_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP)
);

CREATE INDEX IF NOT EXISTS idx_monitoring_workflow_time ON model_monitoring_events(workflow_name, created_at DESC);

CREATE TABLE IF NOT EXISTS model_lifecycle_audit (
    id TEXT PRIMARY KEY,
    workflow_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    action TEXT NOT NULL,
    actor TEXT NOT NULL DEFAULT 'system',
    dataset_version TEXT,
    consent_verified INTEGER NOT NULL DEFAULT 0,
    ground_truth_verified INTEGER NOT NULL DEFAULT 0,
    details_json TEXT,
    created_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP)
);

CREATE INDEX IF NOT EXISTS idx_lifecycle_audit_workflow ON model_lifecycle_audit(workflow_name, created_at DESC);

CREATE TABLE IF NOT EXISTS assessment_history (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    assessment_id TEXT NOT NULL,
    recorded_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP),
    modality TEXT NOT NULL CHECK (modality IN ('voice', 'handwriting', 'gait', 'multimodal')),
    quality_score REAL,
    model_output_score REAL,
    model_version TEXT,
    key_biomarker_name TEXT,
    key_biomarker_value REAL,
    baseline_delta REAL,
    measurement_change_note TEXT,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
    FOREIGN KEY (assessment_id) REFERENCES assessments(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_history_user_modality ON assessment_history(user_id, modality, recorded_at);
