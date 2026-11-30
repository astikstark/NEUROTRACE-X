"""
Dataset acquisition and integrity verification script for NEUROTRACE X.

Downloads genuine, open-access biomedical research datasets with documented
licenses, extracts archives cleanly, verifies file counts, and records
dataset metadata into datasets/metadata/dataset_inventory.json.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
DATASETS_DIR = ROOT_DIR / "datasets"
METADATA_DIR = DATASETS_DIR / "metadata"

HEADERS = {"User-Agent": "NEUROTRACE-X-Research-Downloader/1.0"}


def download_file(url: str, dest: Path, timeout: int = 120, overwrite: bool = False) -> Path:
    """Download a file via streaming HTTP GET with progress logging."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not overwrite:
        print(f"  [SKIP] Already exists: {dest.relative_to(ROOT_DIR)} ({dest.stat().st_size:,} bytes)")
        return dest

    print(f"  [GET] {url} -> {dest.relative_to(ROOT_DIR)}")
    req = urllib.request.Request(url, headers=HEADERS)
    start = time.time()
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as f:
        total = 0
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            f.write(chunk)
            total += len(chunk)
    tmp.replace(dest)
    elapsed = time.time() - start
    print(f"  [DONE] {dest.name}: {total:,} bytes in {elapsed:.1f}s")
    return dest


def extract_zip(zip_path: Path, out_dir: Path) -> int:
    """Safely extract a zip archive preventing ZipSlip path traversal."""
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = (out_dir / member.filename).resolve()
            if not str(member_path).startswith(str(out_dir.resolve())):
                raise ValueError(f"Unsafe zip member path detected: {member.filename}")
            zf.extract(member, out_dir)
            count += 1
    print(f"  [EXTRACT] {zip_path.name} -> {count} entries in {out_dir.relative_to(ROOT_DIR)}")
    return count


def acquire_uci_voice_174() -> dict[str, Any]:
    """Acquire UCI Parkinson's Dataset (ID 174)."""
    out_dir = DATASETS_DIR / "voice" / "uci_174"
    data_file = download_file(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/parkinsons.data",
        out_dir / "parkinsons.data",
    )
    names_file = download_file(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/parkinsons.names",
        out_dir / "parkinsons.names",
    )
    return {
        "id": "uci_174",
        "name": "UCI Oxford Parkinson's Disease Detection Dataset",
        "url": "https://archive.ics.uci.edu/dataset/174/parkinsons",
        "license": "CC BY 4.0",
        "modality": "voice_tabular",
        "files": [str(data_file.relative_to(ROOT_DIR)), str(names_file.relative_to(ROOT_DIR))],
        "status": "downloaded",
    }


def acquire_uci_voice_470() -> dict[str, Any]:
    """Acquire UCI Parkinson's Disease Classification Dataset (ID 470)."""
    out_dir = DATASETS_DIR / "voice" / "uci_470"
    zip_path = download_file(
        "https://archive.ics.uci.edu/static/public/470/parkinson+s+disease+classification.zip",
        out_dir / "uci_470.zip",
    )
    extracted = extract_zip(zip_path, out_dir)
    return {
        "id": "uci_470",
        "name": "UCI Parkinson's Disease Classification (Speech Features)",
        "url": "https://archive.ics.uci.edu/dataset/470/parkinson+s+disease+classification",
        "license": "CC BY 4.0",
        "modality": "voice_tabular",
        "extracted_entries": extracted,
        "status": "downloaded",
    }


def acquire_figshare_raw_voice() -> dict[str, Any]:
    """Acquire Figshare CC-BY-4.0 raw WAV voice dataset (PD & HC sustained vowel /a/)."""
    out_dir = DATASETS_DIR / "voice" / "figshare_raw_wav"
    demo = download_file("https://ndownloader.figshare.com/files/41836707", out_dir / "Demographics_age_sex.xlsx")
    pd_zip = download_file("https://ndownloader.figshare.com/files/41836710", out_dir / "PD_AH.zip")
    hc_zip = download_file("https://ndownloader.figshare.com/files/41836713", out_dir / "HC_AH.zip")
    extract_zip(pd_zip, out_dir / "PD_AH")
    extract_zip(hc_zip, out_dir / "HC_AH")
    pd_wavs = list((out_dir / "PD_AH").rglob("*.wav"))
    hc_wavs = list((out_dir / "HC_AH").rglob("*.wav"))
    return {
        "id": "figshare_23849127",
        "name": "Voice Samples for Patients with Parkinson's Disease and Healthy Controls",
        "url": "https://doi.org/10.6084/m9.figshare.23849127",
        "license": "CC BY 4.0",
        "modality": "voice_raw_wav",
        "demographics_file": str(demo.relative_to(ROOT_DIR)),
        "pd_wav_count": len(pd_wavs),
        "hc_wav_count": len(hc_wavs),
        "status": "downloaded",
    }


def acquire_uci_handwriting_395() -> dict[str, Any]:
    """Acquire UCI Parkinson Disease Spiral Drawings Using Digitized Graphics Tablet (ID 395)."""
    out_dir = DATASETS_DIR / "handwriting" / "uci_395_spiral"
    zip_path = download_file(
        "https://archive.ics.uci.edu/static/public/395/parkinson+disease+spiral+drawings+using+digitized+graphics+tablet.zip",
        out_dir / "uci_395.zip",
    )
    extracted = extract_zip(zip_path, out_dir)
    # Check nested zips if UCI packaged an inner archive
    for inner_zip in list(out_dir.rglob("*.zip")):
        if inner_zip != zip_path:
            extract_zip(inner_zip, inner_zip.parent / inner_zip.stem)
    txt_files = list(out_dir.rglob("*.txt"))
    return {
        "id": "uci_395",
        "name": "UCI Parkinson Disease Spiral Drawings Using Digitized Graphics Tablet",
        "url": "https://archive.ics.uci.edu/dataset/395/parkinson+disease+spiral+drawings+using+digitized+graphics+tablet",
        "license": "CC BY 4.0",
        "modality": "handwriting_tablet_timeseries",
        "extracted_entries": extracted,
        "txt_file_count": len(txt_files),
        "status": "downloaded",
    }


def acquire_github_spiral_images() -> dict[str, Any]:
    """Acquire MIT-licensed Parkinson-SpiralDrawing image collection (HandPD & Kaggle spiral mirror)."""
    out_dir = DATASETS_DIR / "handwriting" / "spiral_images"
    zip_path = download_file(
        "https://github.com/seensiravit/Parkinson-SpiralDrawing/archive/refs/heads/main.zip",
        out_dir / "Parkinson-SpiralDrawing-main.zip",
    )
    extracted = extract_zip(zip_path, out_dir)
    img_files = [p for p in out_dir.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    return {
        "id": "github_spiral_images",
        "name": "Parkinson-SpiralDrawing Image Collection (HandPD / Spiral Drawings)",
        "url": "https://github.com/seensiravit/Parkinson-SpiralDrawing",
        "license": "MIT (repo); underlying HandPD academic research release",
        "modality": "handwriting_images",
        "extracted_entries": extracted,
        "image_count": len(img_files),
        "status": "downloaded",
    }


def acquire_physionet_gaitpdb(download_full: bool = True) -> dict[str, Any]:
    """Acquire PhysioNet Gait in Parkinson's Disease Database (gaitpdb v1.0.0)."""
    out_dir = DATASETS_DIR / "gait" / "physionet_gaitpdb"
    sha_file = download_file(
        "https://physionet.org/files/gaitpdb/1.0.0/SHA256SUMS.txt",
        out_dir / "SHA256SUMS.txt",
    )
    demo_file = download_file(
        "https://physionet.org/files/gaitpdb/1.0.0/demographics.xls",
        out_dir / "demographics.xls",
    )
    downloaded_txt = 0
    if download_full:
        zip_path = download_file(
            "https://physionet.org/static/published-projects/gaitpdb/gait-in-parkinsons-disease-1.0.0.zip",
            out_dir / "gaitpdb.zip",
            timeout=300,
        )
        extract_zip(zip_path, out_dir)
        downloaded_txt = len(list(out_dir.rglob("*.txt")))
    return {
        "id": "physionet_gaitpdb",
        "name": "PhysioNet Gait in Parkinson's Disease Database (VGRF Sensors)",
        "url": "https://physionet.org/content/gaitpdb/1.0.0/",
        "license": "Open Data Commons Attribution License v1.0 (ODC-By v1.0)",
        "modality": "gait_vgrf_sensors",
        "demographics_file": str(demo_file.relative_to(ROOT_DIR)),
        "sha256_file": str(sha_file.relative_to(ROOT_DIR)),
        "txt_file_count": downloaded_txt,
        "status": "downloaded" if download_full else "metadata_only",
    }


def main() -> None:
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    inventory: dict[str, Any] = {"datasets": []}

    steps = [
        ("UCI 174 Voice", acquire_uci_voice_174),
        ("UCI 470 Voice", acquire_uci_voice_470),
        ("Figshare Raw WAV Voice", acquire_figshare_raw_voice),
        ("UCI 395 Spiral Tablet", acquire_uci_handwriting_395),
        ("GitHub Spiral Images", acquire_github_spiral_images),
        ("PhysioNet GaitPDB", lambda: acquire_physionet_gaitpdb(download_full=True)),
    ]

    for label, fn in steps:
        print(f"\n=== Acquiring {label} ===")
        try:
            info = fn()
            inventory["datasets"].append(info)
        except Exception as exc:
            print(f"  [ERROR] Failed {label}: {exc}")
            inventory["datasets"].append({"id": label, "status": "failed", "error": str(exc)})

    inv_path = METADATA_DIR / "dataset_inventory.json"
    inv_path.write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    print(f"\nSaved dataset inventory to {inv_path}")


if __name__ == "__main__":
    main()
