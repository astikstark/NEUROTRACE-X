"""Application configuration using Pydantic Settings."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
IS_VERCEL = bool(os.getenv("VERCEL") or os.getenv("VERCEL_ENV"))
DEFAULT_TEMP_DIR = (
    Path(tempfile.gettempdir()) / "neurotrace_tmp_uploads"
    if IS_VERCEL
    else (BACKEND_DIR / "tmp_uploads")
)


class Settings(BaseSettings):
    """Centralized typed configuration loaded from environment variables."""

    APP_NAME: str = "NEUROTRACE X"
    APP_VERSION: str = "1.0.0"
    APP_ENV: str = "production" if IS_VERCEL else "development"
    DEBUG: bool = False
    API_V1_PREFIX: str = "/api/v1"

    HOST: str = "127.0.0.1"
    PORT: int = 8000

    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"

    DATABASE_URL: str = f"sqlite:///{(BACKEND_DIR / 'neurotrace.db').as_posix()}"

    MAX_UPLOAD_MB: int = 50
    TEMP_UPLOAD_DIR: str = str(DEFAULT_TEMP_DIR)
    RETAIN_RAW_RECORDINGS: bool = False
    AUTO_CLEANUP_TEMP_FILES: bool = True
    SECRET_KEY: str = "neurotrace-x-local-dev-secret-change-in-prod"

    ML_ARTIFACTS_DIR: str = str(PROJECT_ROOT / "ml" / "artifacts")
    ML_REPORTS_DIR: str = str(PROJECT_ROOT / "ml" / "reports")

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origin_list(self) -> List[str]:
        origins = [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]
        for env_key in ("VERCEL_URL", "VERCEL_BRANCH_URL", "VERCEL_PROJECT_PRODUCTION_URL"):
            host = os.getenv(env_key, "").strip()
            if host:
                origin = host if host.startswith("http") else f"https://{host}"
                if origin not in origins:
                    origins.append(origin)
        return origins

    @property
    def max_upload_bytes(self) -> int:
        return self.MAX_UPLOAD_MB * 1024 * 1024


settings = Settings()
