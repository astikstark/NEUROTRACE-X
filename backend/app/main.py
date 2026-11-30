"""NEUROTRACE X FastAPI Entrypoint."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router as api_router
from app.config import settings
from app.core.security import purge_temp_directory
from app.database import SessionLocal, init_db
from app.services.lifecycle_service import sync_all_versioned_artifacts_to_db
from app.services.model_service import model_manager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("neurotrace_x")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Initializing NEUROTRACE X database and ML model registry...")
    init_db()
    model_manager.reload_all()
    db = SessionLocal()
    try:
        sync_all_versioned_artifacts_to_db(db)
    finally:
        db.close()
    purged = purge_temp_directory()
    if purged:
        logger.info("Purged %d stale temporary upload artifacts on startup.", purged)
    yield
    purge_temp_directory()
    logger.info("NEUROTRACE X shutdown cleanup complete.")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Multimodal AI-Based Parkinson's Disease Screening and Neurological Movement Assessment Research Prototype. "
        "Not a clinically validated diagnostic tool."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def safe_global_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Return sanitized error messages without leaking internal file paths or tracebacks."""
    logger.exception("Unhandled server exception: %s", type(exc).__name__)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An internal processing error occurred. Check server diagnostics."},
    )


app.include_router(api_router)


@app.get("/", tags=["System"])
def root_info() -> dict[str, str]:
    return {
        "name": settings.APP_NAME,
        "tagline": "Detect Patterns. Understand Movement. Track Change.",
        "docs": "/docs",
        "health": f"{settings.API_V1_PREFIX}/health",
    }
