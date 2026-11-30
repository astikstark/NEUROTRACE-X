"""PDF Report Generation and Content Verification Tests."""

from __future__ import annotations

import io
from datetime import datetime, timezone

from pypdf import PdfReader

from app.services.report_service import generate_assessment_pdf


def test_pdf_report_generation_non_empty_with_disclaimer() -> None:
    sample_detail = {
        "id": "11111111-2222-3333-4444-555555555555",
        "subject_code": "PARTICIPANT-TEST",
        "assessment_type": "multimodal",
        "status": "completed",
        "overall_quality_score": 88.5,
        "created_at": datetime.now(timezone.utc),
        "voice": {
            "workflow_type": "raw_audio",
            "quality_score": 89.0,
            "quality_status": "good",
            "model_name": "RandomForest",
            "model_version": "voice-raw-figshare-v1.0",
            "raw_score": 0.42,
            "is_calibrated": False,
            "classification_label": "within_control_reference_range",
            "extracted_features": {"f0_mean_hz": 142.3, "jitter_local_pct": 0.51, "hnr_db": 21.4},
            "shap_explanations": [
                {"feature": "hnr_db", "value": 21.4, "shap_value": -0.12, "direction": "decreases_pattern_score"}
            ],
            "warnings": [],
        },
        "handwriting": None,
        "gait": None,
        "fusion": {
            "fusion_status": "unavailable",
            "fusion_strategy": "late_fusion_withheld_no_matched_cohort",
            "unavailable_reason": "Independent cohorts lack participant matching.",
        },
    }

    pdf_bytes = generate_assessment_pdf(sample_detail)
    assert len(pdf_bytes) > 1500
    assert pdf_bytes[:4] == b"%PDF"

    reader = PdfReader(io.BytesIO(pdf_bytes))
    assert len(reader.pages) >= 1
    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)

    assert "NEUROTRACE X" in full_text
    assert "PARTICIPANT-TEST" in full_text
    assert "11111111-2222-3333-4444-555555555555" in full_text
    assert "NOT a medical diagnosis" in full_text
    assert "voice-raw-figshare-v1.0" in full_text
    assert "UNAVAILABLE" in full_text
