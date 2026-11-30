"""SQLAlchemy database engine, session management, and schema initialization."""

from __future__ import annotations

from typing import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import settings


class Base(DeclarativeBase):
    """Declarative base for ORM models."""


def _normalize_database_url(url: str) -> str:
    if url.startswith("postgres://"):
        return "postgresql://" + url[len("postgres://") :]
    return url


def _build_engine():
    db_url = _normalize_database_url(settings.DATABASE_URL)
    connect_args = {}
    engine_kwargs: dict = {"pool_pre_ping": True, "future": True}
    if db_url.startswith("sqlite"):
        connect_args = {"check_same_thread": False}
    else:
        engine_kwargs["pool_recycle"] = 300
    eng = create_engine(
        db_url,
        connect_args=connect_args,
        **engine_kwargs,
    )
    if db_url.startswith("sqlite"):

        @event.listens_for(eng, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.close()

    return eng


engine = _build_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _apply_sqlite_lifecycle_migrations() -> None:
    """Safely add lifecycle columns to existing SQLite model_registry table if missing."""
    if not settings.DATABASE_URL.startswith("sqlite"):
        return
    required_cols = {
        "dataset_version": "TEXT NOT NULL DEFAULT 'v1.0'",
        "approval_status": "TEXT NOT NULL DEFAULT 'approved_active'",
        "approved_by": "TEXT",
        "approved_at": "TEXT",
        "parent_version": "TEXT",
        "passed_gates": "INTEGER NOT NULL DEFAULT 1",
        "gate_summary_json": "TEXT",
        "comparison_metrics_json": "TEXT",
        "feature_baselines_json": "TEXT",
    }
    with engine.begin() as conn:
        rows = conn.exec_driver_sql("PRAGMA table_info(model_registry)").fetchall()
        existing = {r[1] for r in rows}
        for col, ddl in required_cols.items():
            if col not in existing:
                conn.exec_driver_sql(f"ALTER TABLE model_registry ADD COLUMN {col} {ddl}")


def init_db() -> None:
    """Create database tables if they do not exist and apply lightweight migrations."""
    from app.models import db_models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    _apply_sqlite_lifecycle_migrations()
