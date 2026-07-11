"""Ticker velocity / time-series endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.schemas import TickerStatOut
from app.database import get_session
from app.models import TickerStat
from app.services import queries

router = APIRouter(prefix="/tickers", tags=["tickers"])


def _serialize(s: TickerStat) -> TickerStatOut:
    return TickerStatOut(
        run_id=s.run_id,
        symbol=s.ticker.symbol,
        mentions=s.mentions,
        prev_mentions=s.prev_mentions,
        delta=s.delta,
        velocity=s.velocity,
        velocity_score=s.velocity_score,
        unique_authors=s.unique_authors,
        avg_sentiment=s.avg_sentiment,
        avg_quality=s.avg_quality,
        avg_credibility=s.avg_credibility,
    )


@router.get("/velocity", response_model=list[TickerStatOut])
def top_velocity(
    run_id: int | None = Query(None, description="Defaults to the latest run"),
    limit: int = Query(20, ge=1, le=200),
    session: Session = Depends(get_session),
) -> list[TickerStatOut]:
    return [_serialize(s) for s in queries.top_velocity(session, run_id, limit)]


@router.get("/{symbol}/history", response_model=list[TickerStatOut])
def ticker_history(
    symbol: str,
    limit: int = Query(50, ge=1, le=500),
    session: Session = Depends(get_session),
) -> list[TickerStatOut]:
    return [_serialize(s) for s in queries.ticker_history(session, symbol, limit)]
