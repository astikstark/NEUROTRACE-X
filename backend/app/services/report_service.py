"""
PDF Assessment Report Generation Service using ReportLab (Section 10).

Generates structured, non-empty, scientifically responsible biomedical assessment
PDF reports including:
- NEUROTRACE X branding
- Assessment ID, subject code, timestamp
- Modality availability & recording quality
- Extracted key biomarkers
- Model outputs, calibration status & SHAP explainability
- Model versions & research limitations
- Prominent medical disclaimer (never labelled as confirmed diagnosis)
"""

from __future__ import annotations

import io
import json
from datetime import datetime
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.schemas.assessments import MEDICAL_DISCLAIMER


def _safe_json(raw: str | dict | list | None) -> Any:
    if raw is None:
        return None
    if isinstance(raw, (dict, list)):
        return raw
    try:
        return json.loads(raw)
    except Exception:
        return None


def generate_assessment_pdf(assessment_data: dict[str, Any]) -> bytes:
    """Build a complete PDF report in memory and return its raw PDF bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"NEUROTRACE X Assessment Report {assessment_data.get('id', '')}",
        author="NEUROTRACE X Research Platform",
    )

    styles = getSampleStyleSheet()
    navy = colors.HexColor("#0A1628")
    cyan = colors.HexColor("#0EA5E9")
    slate = colors.HexColor("#334155")
    light_bg = colors.HexColor("#F1F5F9")
    warn_bg = colors.HexColor("#FEF3C7")
    warn_border = colors.HexColor("#D97706")

    title_style = ParagraphStyle(
        "NTXTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=navy,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "NTXSubtitle",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=cyan,
        spaceAfter=10,
    )
    h2_style = ParagraphStyle(
        "NTXH2",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=navy,
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "NTXBody",
        parent=styles["Normal"],
        fontSize=9,
        leading=13,
        textColor=slate,
    )
    disclaimer_style = ParagraphStyle(
        "NTXDisclaimer",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#78350F"),
    )

    story: list[Any] = []

    # Header
    story.append(Paragraph("NEUROTRACE X — Neurological Movement Assessment Report", title_style))
    story.append(
        Paragraph(
            "Multimodal AI-Based Parkinson's Disease Screening Research Prototype | Detect Patterns. Understand Movement. Track Change.",
            subtitle_style,
        )
    )

    # Prominent Medical Disclaimer Box
    disc_table = Table(
        [[Paragraph(f"<b>IMPORTANT RESEARCH DISCLAIMER:</b> {MEDICAL_DISCLAIMER}", disclaimer_style)]],
        colWidths=[178 * mm],
    )
    disc_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), warn_bg),
                ("BOX", (0, 0), (-1, -1), 1.0, warn_border),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    story.append(disc_table)
    story.append(Spacer(1, 8))

    # Assessment Summary Metadata
    created_at = assessment_data.get("created_at", "")
    if isinstance(created_at, datetime):
        created_at = created_at.strftime("%Y-%m-%d %H:%M:%S UTC")

    voice = assessment_data.get("voice")
    handwriting = assessment_data.get("handwriting")
    gait = assessment_data.get("gait")
    fusion = assessment_data.get("fusion")

    meta_rows = [
        ["Assessment ID", str(assessment_data.get("id", "N/A")), "Participant Code", str(assessment_data.get("subject_code", "N/A"))],
        ["Date / Timestamp", str(created_at), "Assessment Type", str(assessment_data.get("assessment_type", "N/A")).upper()],
        ["Overall Quality", f"{assessment_data.get('overall_quality_score', 'N/A')}", "Status", str(assessment_data.get("status", "N/A")).upper()],
        [
            "Modalities Present",
            ", ".join(
                [m for m, present in [("Voice", voice), ("Handwriting", handwriting), ("Gait", gait)] if present]
            ) or "None",
            "Multimodal Fusion",
            str((fusion or {}).get("fusion_status", "not_requested")).upper(),
        ],
    ]
    meta_table = Table(meta_rows, colWidths=[34 * mm, 55 * mm, 34 * mm, 55 * mm])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), light_bg),
                ("BACKGROUND", (2, 0), (2, -1), light_bg),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(meta_table)

    def _add_modality_section(title: str, mod_data: dict[str, Any] | None) -> None:
        story.append(Paragraph(title, h2_style))
        if not mod_data:
            story.append(Paragraph("Modality not included in this assessment.", body_style))
            return

        model_name = mod_data.get("model_name") or "Feature extraction only (no compatible trained model)"
        model_ver = mod_data.get("model_version") or "N/A"
        raw_score = mod_data.get("raw_score")
        cal_prob = mod_data.get("calibrated_probability")
        is_cal = bool(mod_data.get("is_calibrated", False))
        q_score = mod_data.get("quality_score")
        q_status = mod_data.get("quality_status", "N/A")
        label = mod_data.get("classification_label") or "N/A (statistical screening withheld)"

        score_str = f"{raw_score:.4f}" if isinstance(raw_score, (int, float)) else "Unavailable"
        cal_str = (
            f"{cal_prob:.4f} (Calibrated)"
            if is_cal and isinstance(cal_prob, (int, float))
            else "Not calibrated / withheld"
        )

        summary_rows = [
            ["Quality Score", f"{q_score:.1f}/100 ({q_status})" if isinstance(q_score, (int, float)) else "N/A", "Model / Version", f"{model_name} ({model_ver})"],
            ["Model Pattern Score", score_str, "Calibrated Probability", cal_str],
            ["Screening Indicator", str(label), "Workflow", str(mod_data.get("workflow_type") or mod_data.get("task_type") or mod_data.get("source_type") or "N/A")],
        ]
        st = Table(summary_rows, colWidths=[36 * mm, 53 * mm, 36 * mm, 53 * mm])
        st.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), light_bg),
                    ("BACKGROUND", (2, 0), (2, -1), light_bg),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                    ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(st)
        story.append(Spacer(1, 5))

        # Top extracted features
        feats = _safe_json(mod_data.get("extracted_features") or mod_data.get("extracted_features_json")) or {}
        if isinstance(feats, dict) and feats:
            top_items = list(feats.items())[:12]
            feat_rows = [["Extracted Feature", "Measured Value", "Extracted Feature", "Measured Value"]]
            for i in range(0, len(top_items), 2):
                k1, v1 = top_items[i]
                v1_str = f"{v1:.4f}" if isinstance(v1, (int, float)) else str(v1)
                if i + 1 < len(top_items):
                    k2, v2 = top_items[i + 1]
                    v2_str = f"{v2:.4f}" if isinstance(v2, (int, float)) else str(v2)
                else:
                    k2, v2_str = "", ""
                feat_rows.append([str(k1), v1_str, str(k2), v2_str])
            ft = Table(feat_rows, colWidths=[52 * mm, 37 * mm, 52 * mm, 37 * mm])
            ft.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), navy),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                        ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                        ("TOPPADDING", (0, 0), (-1, -1), 3),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                    ]
                )
            )
            story.append(ft)
            story.append(Spacer(1, 4))

        # SHAP Explainability
        shap_items = _safe_json(mod_data.get("shap_explanations") or mod_data.get("shap_explanation_json")) or []
        if isinstance(shap_items, list) and shap_items:
            shap_rows = [["Top Explainability Driver (SHAP)", "Measured Value", "SHAP Contribution", "Effect Direction"]]
            for item in shap_items[:6]:
                shap_rows.append(
                    [
                        str(item.get("feature", "")),
                        f"{float(item.get('value', 0.0)):.4f}",
                        f"{float(item.get('shap_value', 0.0)):+.4f}",
                        str(item.get("direction", "")),
                    ]
                )
            sht = Table(shap_rows, colWidths=[58 * mm, 32 * mm, 34 * mm, 54 * mm])
            sht.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                        ("FONTSIZE", (0, 0), (-1, -1), 7.6),
                        ("TOPPADDING", (0, 0), (-1, -1), 3),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                    ]
                )
            )
            story.append(sht)

        warnings_list = _safe_json(mod_data.get("warnings") or mod_data.get("warnings_json")) or []
        if isinstance(warnings_list, list) and warnings_list:
            story.append(Spacer(1, 3))
            story.append(Paragraph("<b>Signal Quality Notes:</b> " + "; ".join(str(w) for w in warnings_list), body_style))

    _add_modality_section("1. Module A — Voice & Speech Analysis", voice)
    _add_modality_section("2. Module B — Handwriting & Micro-Tremor Analysis", handwriting)
    _add_modality_section("3. Module C — Gait & Pose Movement Analysis", gait)

    # Multimodal Fusion Section
    story.append(Paragraph("4. Multimodal Fusion Engine", h2_style))
    if fusion:
        f_status = fusion.get("fusion_status", "unavailable")
        story.append(Paragraph(f"<b>Fusion Status:</b> {str(f_status).upper()} ({fusion.get('fusion_strategy', 'N/A')})", body_style))
        if f_status == "available":
            story.append(
                Paragraph(
                    f"<b>Combined Pattern Score:</b> {fusion.get('combined_score')} | "
                    f"<b>Reliability Index:</b> {fusion.get('reliability_index')} | "
                    f"<b>Model Version:</b> {fusion.get('model_version')}",
                    body_style,
                )
            )
        else:
            story.append(Paragraph(f"<b>Reason Fusion Withheld:</b> {fusion.get('unavailable_reason', 'Not available')}", body_style))
    else:
        story.append(Paragraph("No multimodal fusion evaluation was run for this assessment.", body_style))

    # Research Limitations & Footer
    story.append(Paragraph("5. Scientific Scope & Research Limitations", h2_style))
    limitations = [
        "1. Models trained on public research datasets reflect cohort demographics and recording conditions of those studies and may shift under consumer microphones, touchscreens, or smartphone cameras.",
        "2. Voice raw-audio and tabular-UCI workflows operate on distinct feature spaces and are explicitly separated.",
        "3. Uncalibrated monocular 2D walking videos do not yield absolute physical stride length (meters) or speed (m/s).",
        "4. Observed longitudinal changes reflect signal measurement differences and model output variance, not confirmed clinical progression.",
        "5. Raw audio and video recordings are processed transiently and purged immediately unless explicit research retention consent is given.",
    ]
    for lim in limitations:
        story.append(Paragraph(lim, body_style))

    doc.build(story)
    return buf.getvalue()
