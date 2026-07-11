"""Test fixtures.

Points the app at an isolated temp SQLite file *before* importing any app module
(the engine is built at import time from ``DATABASE_URL``). Each test gets a
freshly-recreated schema for full isolation.
"""

from __future__ import annotations

import os
import tempfile

import pytest

# --- Must run before importing app.* ---
_TMP = tempfile.NamedTemporaryFile(suffix=".db", delete=False)  # noqa: SIM115
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP.name}"
os.environ["REDDIT_BACKEND"] = "mock"
os.environ["LLM_BACKEND"] = "mock"
os.environ["APP_ENV"] = "development"

import app.models  # noqa: E402,F401  (register mappers)
from app.database import Base, SessionLocal, engine  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_schema():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)


@pytest.fixture
def session():
    s = SessionLocal()
    try:
        yield s
    finally:
        s.close()
