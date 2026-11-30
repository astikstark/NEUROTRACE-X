"""Security, validation, temporary file lifecycle, and DPDP privacy helpers."""

from __future__ import annotations

import os
import re
import secrets
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from fastapi import HTTPException, UploadFile, status

from app.config import settings

SAFE_SUBJECT_RE = re.compile(r"^[A-Za-z0-9_-]{2,48}$")

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".webm"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def sanitize_subject_code(subject_code: str | None) -> str:
    """Validate and normalize a pseudonymized participant subject code."""
    code = (subject_code or "PARTICIPANT-001").strip()
    if not SAFE_SUBJECT_RE.match(code):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Subject code must be 2-48 alphanumeric, underscore, or hyphen characters.",
        )
    return code


def validate_upload_filename(filename: str | None, allowed_extensions: set[str]) -> str:
    """Reject empty filenames, path traversal attempts, and disallowed extensions."""
    if not filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must include a valid filename.",
        )
    # Strip any directory components to prevent path traversal
    clean_name = Path(filename).name
    if clean_name != filename and (".." in filename or "/" in filename or "\\" in filename):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid filename: path separators and traversal sequences are forbidden.",
        )
    if "\x00" in clean_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid filename containing null byte.",
        )
    ext = Path(clean_name).suffix.lower()
    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file extension '{ext}'. Allowed: {sorted(allowed_extensions)}.",
        )
    return ext


async def read_upload_limited(upload: UploadFile, max_bytes: int | None = None) -> bytes:
    """Read an uploaded file incrementally while enforcing strict byte limits and non-empty check."""
    limit = max_bytes or settings.max_upload_bytes
    chunks: list[bytes] = []
    total = 0
    chunk_size = 256 * 1024
    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"File exceeds maximum allowed upload size of {limit // (1024 * 1024)} MB.",
            )
        chunks.append(chunk)

    data = b"".join(chunks)
    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty (0 bytes).",
        )
    return data


@contextmanager
def secure_temp_file(suffix: str, data: bytes) -> Iterator[Path]:
    """Write uploaded bytes to an isolated temp file and guarantee deletion on exit."""
    temp_root = Path(settings.TEMP_UPLOAD_DIR).resolve()
    temp_root.mkdir(parents=True, exist_ok=True)
    token = secrets.token_hex(12)
    fd, raw_path = tempfile.mkstemp(prefix=f"ntx_{token}_", suffix=suffix, dir=str(temp_root))
    path = Path(raw_path)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        yield path
    finally:
        if settings.AUTO_CLEANUP_TEMP_FILES and path.exists():
            try:
                path.unlink()
            except OSError:
                pass


def purge_temp_directory() -> int:
    """Remove any leftover temporary uploaded files."""
    temp_root = Path(settings.TEMP_UPLOAD_DIR).resolve()
    if not temp_root.exists():
        return 0
    removed = 0
    for item in temp_root.iterdir():
        try:
            if item.is_file():
                item.unlink()
                removed += 1
            elif item.is_dir():
                shutil.rmtree(item, ignore_errors=True)
                removed += 1
        except OSError:
            pass
    return removed
