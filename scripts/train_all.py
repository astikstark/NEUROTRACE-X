"""
Master ML Training Orchestrator for NEUROTRACE X.

Runs actual reproducible training, evaluation, calibration, SHAP explanation,
and Joblib serialization for all available genuine datasets:
1. Voice Tabular Workflow A (UCI ID 174 + UCI ID 470 benchmark)
2. Voice Raw Audio Workflow B (Figshare 23849127 CC-BY-4.0 .wav corpus)
3. Handwriting Spiral & Tremor (UCI ID 395 digitized tablet trajectories)
4. Gait VGRF Sensors (PhysioNet gaitpdb 166-subject dataset)
5. Multimodal Fusion Cohort Audit (verifies matched data policy)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.training.train_fusion import audit_and_report_fusion_status
from ml.training.train_gait import train_gait_physionet_vgrf
from ml.training.train_handwriting import train_handwriting_uci395
from ml.training.train_voice import (
    train_voice_raw_wav,
    train_voice_uci_174,
    train_voice_uci_470_benchmark,
)


def main() -> None:
    t0 = time.perf_counter()
    summary: dict[str, dict] = {}

    summary["voice_uci_174"] = train_voice_uci_174()
    summary["voice_uci_470"] = train_voice_uci_470_benchmark()
    summary["voice_raw"] = train_voice_raw_wav()
    summary["handwriting_uci395"] = train_handwriting_uci395()
    summary["gait_vgrf_physionet"] = train_gait_physionet_vgrf()
    summary["fusion_audit"] = audit_and_report_fusion_status()

    elapsed = round(time.perf_counter() - t0, 2)
    out_summary = ROOT_DIR / "ml" / "reports" / "training_summary.json"
    out_summary.write_text(
        json.dumps({"elapsed_seconds": elapsed, "workflows": summary}, indent=2),
        encoding="utf-8",
    )
    print(f"\nAll NEUROTRACE X ML workflows completed in {elapsed:.2f}s. Summary saved to {out_summary}")


if __name__ == "__main__":
    main()
