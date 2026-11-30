export interface ShapFeatureContribution {
  feature: string;
  value: number;
  shap_value: number;
  direction: 'increases_pattern_score' | 'decreases_pattern_score' | 'neutral';
}

export interface ModalityPredictionBlock {
  modality: 'voice' | 'handwriting' | 'gait' | 'fusion';
  available: boolean;
  workflow_type: string;
  model_used: string | null;
  model_version: string | null;
  model_status: 'trained_and_loaded' | 'feature_extraction_only' | 'unavailable';
  raw_score: number | null;
  calibrated_probability: number | null;
  is_calibrated: boolean;
  classification_label: string | null;
  quality_score: number;
  quality_status: 'good' | 'fair' | 'poor' | 'invalid';
  warnings: string[];
  shap_explanations: ShapFeatureContribution[];
}

export interface VoiceAnalyzeResponse {
  assessment_id: string;
  subject_code: string;
  created_at: string;
  workflow_type: 'raw_audio' | 'tabular_uci';
  audio_duration_sec: number | null;
  sample_rate_hz: number | null;
  silence_ratio: number | null;
  snr_db: number | null;
  extracted_features: Record<string, number>;
  prediction: ModalityPredictionBlock;
  processing_ms: number;
  raw_recording_retained: boolean;
  disclaimer: string;
}

export interface StrokePoint {
  x: number;
  y: number;
  t: number;
  event: 'down' | 'move' | 'up';
  pressure?: number;
}

export interface HandwritingAnalyzeResponse {
  assessment_id: string;
  subject_code: string;
  created_at: string;
  task_type: string;
  stroke_count: number;
  point_count: number;
  duration_sec: number;
  extracted_features: Record<string, number>;
  processed_preview_b64: string | null;
  spectrum_summary: Array<{ freq_hz: number; power_norm: number }>;
  prediction: ModalityPredictionBlock;
  processing_ms: number;
  disclaimer: string;
}

export interface GaitTimelinePoint {
  time_sec: number;
  left_knee_angle_deg: number | null;
  right_knee_angle_deg: number | null;
  left_ankle_y: number | null;
  right_ankle_y: number | null;
  hip_sway_x: number | null;
  shoulder_tilt_deg: number | null;
}

export interface GaitAnalyzeResponse {
  assessment_id: string;
  subject_code: string;
  created_at: string;
  source_type: 'video_pose' | 'sensor_vgrf';
  duration_sec: number;
  fps: number | null;
  frames_processed: number;
  pose_detection_rate: number | null;
  extracted_features: Record<string, number>;
  timeline: GaitTimelinePoint[];
  skeleton_preview_b64: string | null;
  calibration_note: string;
  prediction: ModalityPredictionBlock;
  processing_ms: number;
  raw_recording_retained: boolean;
  disclaimer: string;
}

export interface FusionAnalyzeResponse {
  assessment_id: string;
  subject_code: string;
  created_at: string;
  fusion_status: 'available' | 'unavailable';
  fusion_strategy: string;
  unavailable_reason: string | null;
  missing_data_explanation: string | null;
  modalities_evaluated: string[];
  independent_outputs: Record<string, ModalityPredictionBlock>;
  modality_weights: Record<string, number>;
  combined_score: number | null;
  calibrated_probability: number | null;
  is_calibrated: boolean;
  classification_label: string | null;
  reliability_index: number | null;
  disclaimer: string;
}

export interface AssessmentSummaryItem {
  id: string;
  subject_code: string;
  assessment_type: string;
  status: string;
  voice_available: boolean;
  handwriting_available: boolean;
  gait_available: boolean;
  fusion_available: boolean;
  overall_quality_score: number | null;
  primary_score: number | null;
  primary_label: string | null;
  model_version: string | null;
  created_at: string;
}

export interface AssessmentDetailResponse {
  id: string;
  subject_code: string;
  assessment_type: string;
  status: string;
  notes: string | null;
  overall_quality_score: number | null;
  created_at: string;
  voice: Record<string, unknown> | null;
  handwriting: Record<string, unknown> | null;
  gait: Record<string, unknown> | null;
  fusion: Record<string, unknown> | null;
  disclaimer: string;
}

export interface LongitudinalPoint {
  id: string;
  assessment_id: string;
  recorded_at: string;
  modality: string;
  quality_score: number | null;
  model_output_score: number | null;
  model_version: string | null;
  key_biomarker_name: string | null;
  key_biomarker_value: number | null;
  baseline_delta: number | null;
  measurement_change_note: string | null;
}

export interface DashboardSummaryResponse {
  total_assessments: number;
  assessments_by_type: Record<string, number>;
  average_quality_score: number | null;
  active_models_count: number;
  modalities_ready: Record<string, boolean>;
  fusion_ready: boolean;
  fusion_readiness_note: string;
  recent_assessments: AssessmentSummaryItem[];
  longitudinal_series: LongitudinalPoint[];
  baseline_summary: Record<string, Record<string, unknown>>;
  model_alerts?: Array<{
    workflow_name: string;
    status: string;
    alert_message: string;
  }>;
  disclaimer: string;
}

export interface ModelStatusItem {
  modality: string;
  workflow_name: string;
  model_name: string;
  model_version: string;
  dataset_source: string;
  dataset_version?: string;
  approval_status?: string;
  is_calibrated: boolean;
  is_active: boolean;
  metrics: {
    accuracy?: number;
    precision?: number;
    recall?: number;
    f1_score?: number;
    sensitivity?: number;
    specificity?: number;
    roc_auc?: number | null;
    pr_auc?: number | null;
    confusion_matrix?: { tn: number; fp: number; fn: number; tp: number };
    calibration?: { brier_score: number; ece: number; calibration_acceptable: boolean };
    n_samples?: number;
  };
  calibration_metrics: Record<string, unknown> | null;
  feature_count: number;
  trained_at: string;
  notes: string | null;
}

export interface ModelsStatusResponse {
  models: ModelStatusItem[];
  modality_summary: Record<string, { loaded: boolean; description: string }>;
  fusion_policy: string;
}

export interface HealthResponse {
  status: 'healthy' | 'degraded';
  app_name: string;
  version: string;
  database_connected: boolean;
  loaded_models: Record<string, boolean>;
  uptime_seconds: number;
  timestamp: string;
}

export interface ConsentRecord {
  id: string;
  subject_code: string;
  consent_version: string;
  accepted: boolean;
  retain_raw_recordings: boolean;
  dpdp_notice_acknowledged: boolean;
  consented_at: string;
  revoked_at: string | null;
}

export interface GateEvaluationItem {
  gate: string;
  criterion: string;
  active_value: number;
  candidate_value: number;
  passed: boolean;
}

export interface LifecycleModelVersion {
  id: string;
  modality: string;
  workflow_name: string;
  model_name: string;
  model_version: string;
  dataset_source: string;
  dataset_version: string;
  is_calibrated: boolean;
  is_active: boolean;
  approval_status: string;
  approved_by: string | null;
  approved_at: string | null;
  parent_version: string | null;
  passed_gates: boolean;
  gate_summary: GateEvaluationItem[];
  comparison_metrics: {
    independent_test_samples?: number;
    active_version?: string;
    active_metrics?: Record<string, unknown>;
    candidate_version?: string;
    candidate_metrics?: Record<string, unknown>;
  } | null;
  metrics: Record<string, unknown>;
  calibration_metrics: Record<string, unknown>;
  feature_count: number;
  trained_at: string;
  notes: string | null;
}

export interface WorkflowHealthItem {
  events_count: number;
  avg_quality_score: number | null;
  avg_drift_score: number;
  drift_alerts: number;
  degradation_alerts: number;
  status: 'no_inference_events_yet' | 'healthy' | 'drift_warning' | 'degradation_flagged';
  alert_message: string | null;
}

export interface MonitoringEventItem {
  id: string;
  workflow_name: string;
  model_version: string;
  assessment_id: string | null;
  input_quality_score: number;
  missing_feature_ratio: number;
  drift_score: number;
  out_of_range_ratio: number;
  prediction_score: number | null;
  drift_flagged: boolean;
  degradation_flagged: boolean;
  flag_reason: string | null;
  top_drifted_features: Array<{
    feature: string;
    value: number;
    z_score: number;
    train_mean: number;
  }>;
  created_at: string;
}

export interface LifecycleAuditItem {
  id: string;
  workflow_name: string;
  model_version: string;
  action: string;
  actor: string;
  dataset_version: string | null;
  consent_verified: boolean;
  ground_truth_verified: boolean;
  details: Record<string, unknown>;
  created_at: string;
}

export interface LifecycleOverviewResponse {
  active_workflows: Record<string, boolean>;
  workflow_health: Record<string, WorkflowHealthItem>;
  versions: LifecycleModelVersion[];
  recent_monitoring_events: MonitoringEventItem[];
  audit_log: LifecycleAuditItem[];
  governance_policy: {
    auto_retrain_on_user_assessment: boolean;
    auto_promote_without_approval: boolean;
    requires_consent_and_ground_truth_labels: boolean;
    unverified_predictions_as_labels_forbidden: boolean;
  };
}

export interface RetrainResponse {
  workflow_name: string;
  model_name: string;
  model_version: string;
  parent_version: string;
  dataset_source: string;
  dataset_version: string;
  approval_status: string;
  passed_gates: boolean;
  gate_summary: GateEvaluationItem[];
  comparison_metrics: Record<string, unknown>;
  metrics: Record<string, unknown>;
  trained_at: string;
  notes: string;
  feature_baselines_count?: number;
}
