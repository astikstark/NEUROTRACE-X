# NEUROTRACE X — Machine Learning Pipeline Methodology

## 1. Leakage Prevention Architecture
Biomedical voice, handwriting, and gait datasets almost always record **multiple repetitions per participant** (e.g., 6 phonations per speaker in UCI 174; 3 reps in UCI 470; 2–3 tasks per subject in UCI 395; 2 walks per subject in PhysioNet `gaitpdb`). Standard random row-level train/test splitting leaks participant identity across splits and produces artificially inflated accuracy.

NEUROTRACE X prevents leakage structurally via `ml/preprocessing/pipeline_utils.py`:
1. **Participant-Grouped Splits (`participant_train_val_test_split`):** Data is split ~70% train / 15% val / 15% test strictly by participant ID (`GroupShuffleSplit` with `assert set(train_groups).isdisjoint(val_groups)` and `isdisjoint(test_groups)`).
2. **In-Fold Preprocessing & Resampling (`build_training_pipeline`):** `SimpleImputer(strategy="median")`, `StandardScaler()`, and `SMOTE(k_neighbors<=3)` are encapsulated inside `imblearn.pipeline.Pipeline` so scaling statistics and synthetic minority samples are computed strictly inside each training fold.
3. **Participant-Grouped Cross-Validation:** `StratifiedGroupKFold` evaluates out-of-fold CV generalization across candidate architectures before held-out test evaluation.

## 2. Candidate Model Architectures & Calibration
Every modality pipeline compares four architectures with fixed `random_state=42`:
- **Logistic Regression** (`C=0.1`, `max_iter=4000`, `lbfgs`)
- **SVM (RBF Kernel)** wrapped in `CalibratedClassifierCV(cv=3, ensemble=False)`
- **Random Forest** (`n_estimators=220`, `max_depth=8`, `min_samples_leaf=2`)
- **XGBoost** (`n_estimators=180`, `max_depth=4`, `learning_rate=0.06`, `subsample=0.85`, `colsample_bytree=0.85`)

Model selection maximizes a calibration-aware CV+validation objective (`0.60 * cv_roc_auc + 0.40 * val_roc_auc - 0.35 * (0.60 * cv_brier + 0.40 * val_brier)`). Before any model's probability is presented as calibrated, held-out test Brier score (`<= 0.20`) and Expected Calibration Error (`ECE <= 0.15`) are checked; models failing either threshold are explicitly flagged `is_calibrated=False` in both the API and PDF report.

## 3. Exploratory Data Analysis & Artifacts
For every workflow, `ml/training/common.py` generates and persists:
- `ml/reports/<workflow>_eda.png`: Class distribution, top-10 feature correlation heatmap, and 2D PCA projection.
- `ml/reports/<workflow>_eval.png`: Held-out test ROC curves, Precision-Recall curves, and Confusion Matrix.
- `ml/reports/<workflow>_shap.png`: Global SHAP `mean(|SHAP|)` top-12 feature attribution bar chart.
- `ml/reports/<workflow>_report.json`: Complete numerical comparison across CV, validation, and test splits.
- `ml/artifacts/<workflow>/model_bundle.joblib`: Versioned Joblib bundle containing fitted pipeline, feature schema, metrics, calibration status, and transformed background matrix for runtime local SHAP explanations.
