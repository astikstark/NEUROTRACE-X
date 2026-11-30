# NEUROTRACE X — ML Model Lifecycle Management & Medical AI Governance

## Overview

NEUROTRACE X implements a production-oriented **ML Model Lifecycle Management System** built specifically for research and screening-support biomedical AI workflows. In medical screening systems, silently retraining live models on unverified user predictions creates catastrophic feedback loops and label contamination. NEUROTRACE X enforces strict separation between **active inference**, **input quality / drift monitoring**, **controlled manual retraining**, **independent test gate evaluation**, and **explicit human approval & rollback**.

---

## Governance Guarantees (15-Point Compliance Matrix)

| Requirement | Implementation in NEUROTRACE X | Source Reference |
|---|---|---|
| 1. Train during initial phase | Offline training scripts (`scripts/train_all.py`, `ml/training/common.py`) fit candidate architectures with participant-grouped splits. | `ml/training/common.py` |
| 2. Save versioned artifacts | Every trained model is stored immutably under `ml/artifacts/<workflow>/versions/<model_version>/model_bundle.joblib` + `metadata.json`, plus `independent_test_set.joblib`. | `ml/training/common.py`, `ml/training/migrate_versioned_artifacts.py` |
| 3. Load existing models for inference | `ModelManager` resolves `active_pointer.json` per workflow and loads pinned Joblib bundles into memory at startup. | `backend/app/services/model_service.py` |
| 4. Never auto-retrain per assessment | Inference routes (`POST /voice/analyze`, `/voice/analyze-tabular`, `/handwriting/analyze`, `/gait/analyze`) run `.predict()` and telemetry logging only; no training path is reachable from user assessment endpoints. | `backend/app/api/routes.py` |
| 5. Store version, date, dataset version, metrics | `model_registry` tracks `model_version`, `trained_at`, `dataset_version`, `dataset_source`, `metrics_json`, `calibration_metrics_json`, `parent_version`, `gate_summary_json`, and `feature_baselines_json`. | `database/schema.sql`, `backend/app/models/db_models.py` |
| 6. Model Registry | SQLite/PostgreSQL `model_registry` synchronized via `sync_all_versioned_artifacts_to_db` on application lifespan startup. | `backend/app/services/lifecycle_service.py`, `backend/app/main.py` |
| 7. Maintain previous versions | All version directories and DB rows are preserved immutably; promoted versions mark prior active rows as `retired_previous` rather than overwriting or deleting them. | `backend/app/services/lifecycle_service.py` |
| 8. Monitor input quality & drift | `evaluate_inference_drift` checks every inference vector against training `mean`, `std`, and `[q05, q95]` distributions (`missing_feature_ratio`, mean `|z|` `drift_score`, `out_of_range_ratio`, `input_quality_score`). | `ml/monitoring/drift_monitor.py` |
| 9. Flag potential degradation | Events with high missing rates (`>= 0.25`), poor signal quality (`< 50.0`), severe distribution shift (`out_of_range_ratio >= 0.35` or `drift_score >= 3.0`), or combined drift + low quality (`< 65.0`) write `ModelMonitoringEvent` alerts, `ModelLifecycleAudit` flags, and surface alerts in both `/models` and `/dashboard`. | `ml/monitoring/drift_monitor.py`, `backend/app/services/lifecycle_service.py` |
| 10. Controlled manual retraining | `POST /api/v1/admin/models/retrain` requires explicit `consent_verified=true` AND `ground_truth_verified=true`, enforces participant-disjoint zero-leakage against `independent_test_set.joblib`, requires valid CSV schema (`participant_id`, binary `label` in `{0, 1}`, matched features), minimum cohort size (`>= 20` rows, `>= 5` participants, both classes), and rejects unverified predictions as labels (`HTTP 422`). | `ml/training/retrain_controlled.py`, `backend/app/api/routes.py` |
| 11. Independent re-evaluation vs active model | Candidate selection runs grouped K-fold CV across the approved retraining cohort without touching `independent_test_set.joblib`; afterwards BOTH active and candidate models are scored side-by-side on the saved `independent_test_set.joblib`. | `ml/training/retrain_controlled.py` |
| 12. Promotion gates & manual approval | 5 quantitative gates (`min_roc_auc_retained`, `min_f1_retained`, `minimum_sensitivity`, `specificity_guard`, `calibration_brier_guard`) classify candidates as `pending_review` or `rejected_failed_gate`. Auto-promotion is forbidden; failing candidates cannot be promoted (`HTTP 422`). | `ml/training/retrain_controlled.py`, `backend/app/services/lifecycle_service.py` |
| 13. Version history & deterministic rollback | `POST /api/v1/admin/models/{workflow_name}/rollback/{version}` switches `active_pointer.json`, updates DB registry rows (`rolled_back` / `approved_active`), reloads `ModelManager` in memory, and writes a `ModelLifecycleAudit` entry. | `backend/app/services/lifecycle_service.py`, `backend/app/services/model_service.py` |
| 14. Administrator Dashboard UI | `/models` (`ModelLifecyclePage.tsx`) displays governance safeguards, live workflow health & drift cards, version registry with expandable gate/holdout comparisons, consent-gated retraining form, Approve & Rollback buttons, telemetry logs, and audit trail. | `frontend/src/pages/ModelLifecyclePage.tsx`, `frontend/src/pages/DashboardPage.tsx` |
| 15. Complete lifecycle documentation | Documented across this specification, REST API docs, QA testing report, and project README. | `docs/MODEL_LIFECYCLE.md` |

---

## Lifecycle State Machine

```text
[Offline / Disjoint Consented & Labelled Training Data]
                        │
   (Requires consent_verified=True AND ground_truth_verified=True)
   (Blocks participant overlap with independent_test_set.joblib)
                        ▼
        Grouped K-Fold CV + Fit Candidate Bundle
                        │
    Re-evaluate Active vs Candidate on independent_test_set.joblib
                        │
          ┌─────────────┴─────────────┐
          ▼                           ▼
   [Gates Passed]               [Gates Failed]
   pending_review            rejected_failed_gate
   (is_active = False)       (is_active = False; Promote -> HTTP 422)
          │
          ▼ (Explicit Admin Action: POST .../approve/{version})
   approved_active
   (Updates active_pointer.json + reloads ModelManager in memory)
   (Previous active version -> retired_previous)
          │
          ▼ (Optional Admin Action: POST .../rollback/{prior_version})
   rolled_back  ──► Prior validated version restored to approved_active
```

---

## Artifact Directory Layout

```text
ml/artifacts/<workflow_key>/
├── active_pointer.json            # Points to currently approved active version
├── model_bundle.joblib            # Mirror copy of active version bundle
├── independent_test_set.joblib    # Immutable held-out participant-grouped evaluation split
└── versions/
    ├── <version_v1.0>/
    │   ├── model_bundle.joblib    # Pipeline, feature names, feature_baselines, SHAP bg
    │   └── metadata.json          # Metrics, calibration, provenance, approval status
    └── <candidate_version>/
        ├── model_bundle.joblib
        └── metadata.json
```

Active v1.0 baseline workflows:
- `voice_uci` -> `voice-uci174-v1.0` (`uci-174-v1`, 22 features)
- `voice_uci_470` -> `voice-uci470-v1.0` (`uci-470-v1`, 752 features)
- `voice_raw` -> `voice-raw-figshare-v1.0` (`figshare-23849127-v1`, 59 features)
- `handwriting` -> `handwriting-uci395-v1.0` (`uci-395-v1`, 31 features)
- `gait_vgrf` -> `gait-vgrf-physionet-v1.0` (`physionet-gaitpdb-1.0.0`, 19 features)
- `gait_pose` -> Feature extraction only (`mediapipe-pose-feature-only`; quality telemetry logged without supervised prediction)

---

## Independent Evaluation Promotion Gates

Every candidate produced by `execute_controlled_retrain` is scored against the currently active bundle on `independent_test_set.joblib` using these five gates:

1. **`min_roc_auc_retained`**: Candidate `ROC-AUC >= max(0.55, active_roc_auc - 0.02)`
2. **`min_f1_retained`**: Candidate `F1 >= max(0.50, active_f1 - 0.03)`
3. **`minimum_sensitivity`**: Candidate `Sensitivity >= 0.60`
4. **`specificity_guard`**: Candidate `Specificity > 0.0` whenever `active_specificity > 0.0`
5. **`calibration_brier_guard`**: Candidate `Brier Score <= active_brier + 0.04`

---

## Drift & Input Quality Monitoring Thresholds

On each inference request, `evaluate_inference_drift` computes:
- `drift_score`: Mean truncated `|z|` across baseline features (`min(|x - mean_train| / std_train, 15.0)`).
- `out_of_range_ratio`: Fraction of baseline features outside training `[q05, q95]`.
- `missing_feature_ratio`: Fraction of required features missing or non-finite.

Trigger thresholds:
- **Drift Flag (`drift_flagged = True`)**: `out_of_range_ratio >= 0.35`, `drift_score >= 3.0`, or `missing_feature_ratio >= 0.25`.
- **Degradation Flag (`degradation_flagged = True`)**: `missing_feature_ratio >= 0.25`, `input_quality_score < 50.0`, or `(drift_flagged and input_quality_score < 65.0)`.
- **Workflow Health Rollup (`workflow_health`)**: Evaluates up to the last 20 monitoring events per workflow:
  - `degradation_flagged` if `degradation_alerts >= 1` or `avg_quality_score < 55.0`
  - `drift_warning` if `drift_alerts >= 2` or `avg_drift_score >= 2.5`
  - `healthy` otherwise.
