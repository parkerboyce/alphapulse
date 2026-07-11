"""Engine + session factory and helpers.

Uses a synchronous engine (SQLAlchemy 2.0 style). SQLite is the zero-config
default for local dev/tests; Postgres is a drop-in via ``DATABASE_URL``.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings
from app.core import get_logger

log = get_logger(__name__)


def _make_engine(url: str) -> Engine:
    connect_args: dict[str, object] = {}
    if url.startswith("sqlite"):
        # Ensure the parent directory exists for file-based SQLite.
        if ":///" in url and not url.endswith(":memory:"):
            db_path = url.split(":///", 1)[1]
            if db_path and db_path != ":memory:":
                Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        connect_args["check_same_thread"] = False
    return create_engine(url, future=True, connect_args=connect_args, pool_pre_ping=True)


engine: Engine = _make_engine(settings.database_url)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False, class_=Session)


def init_db() -> None:
    """Create all tables. Alembic owns migrations in production; this is for
    local/mock bootstrapping and tests."""
    from app import models  # noqa: F401  (register mappers)
    from app.database.base import Base

    Base.metadata.create_all(bind=engine)
    log.info("db.initialized", url=settings.database_url)


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional scope: commit on success, rollback on error, always close."""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_session() -> Iterator[Session]:
    """FastAPI dependency yielding a session (no auto-commit; endpoints commit)."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
