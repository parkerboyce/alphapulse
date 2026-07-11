"""News endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.schemas import NewsOut
from app.database import get_session
from app.models import NewsArticle
from app.services import queries

router = APIRouter(prefix="/news", tags=["news"])


def _serialize(a: NewsArticle) -> NewsOut:
    return NewsOut(
        source=a.source,
        title=a.title,
        summary=a.summary,
        url=a.url,
        published_at=a.published_at,
        lean=a.lean,
        tickers=a.tickers or [],
    )


@router.get("", response_model=list[NewsOut])
def list_news(
    run_id: int | None = Query(None, description="Defaults to the latest run"),
    symbol: str | None = Query(None, description="Filter to a ticker"),
    limit: int = Query(50, ge=1, le=200),
    session: Session = Depends(get_session),
) -> list[NewsOut]:
    return [_serialize(a) for a in queries.news(session, run_id, symbol, limit)]
