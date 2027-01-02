"""Unit tests for NEUROTRACE X configuration and Vercel origin handling."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from app.config import Settings


class TestNeurotraceConfig(unittest.TestCase):
    """Tests for Settings properties and upload limits."""

    def test_cors_origin_list_includes_vercel_hosts_without_duplicates(self) -> None:
        env = {
            "VERCEL_URL": "preview-neurotrace.vercel.app",
            "VERCEL_BRANCH_URL": "https://branch-neurotrace.vercel.app",
            "VERCEL_PROJECT_PRODUCTION_URL": "preview-neurotrace.vercel.app",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = Settings(
                _env_file=None,
                CORS_ORIGINS="http://localhost:5173, https://preview-neurotrace.vercel.app ",
            )
            self.assertEqual(
                cfg.cors_origin_list,
                [
                    "http://localhost:5173",
                    "https://preview-neurotrace.vercel.app",
                    "https://branch-neurotrace.vercel.app",
                ],
            )

    def test_max_upload_bytes_scales_from_megabytes(self) -> None:
        cfg = Settings(_env_file=None, MAX_UPLOAD_MB=25)
        self.assertEqual(cfg.max_upload_bytes, 25 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
