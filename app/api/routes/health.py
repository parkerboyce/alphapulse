"""Health / readiness endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from app import __version__
from app.api.schemas import HealthResponse
from app.config import settings
from app.database import get_session

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse)
def health(session: Session = Depends(get_session)) -> HealthResponse:
    db_ok = True
    try:
        session.execute(text("SELECT 1"))
    except Exception:
        db_ok = False
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        version=__version__,
        env=settings.app_env,
        backends={
            "reddit": settings.reddit_backend,
            "llm": settings.llm_backend,
            "market": settings.market_backend,
        },
        db_ok=db_ok,
    )
