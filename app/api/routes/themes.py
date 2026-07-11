"""Emerging-theme endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.schemas import ThemeOut
from app.database import get_session
from app.models import ThemeSnapshot
from app.services import queries

router = APIRouter(prefix="/themes", tags=["themes"])


def _serialize(t: ThemeSnapshot) -> ThemeOut:
    return ThemeOut(
        label=t.label,
        size=t.size,
        prev_size=t.prev_size,
        velocity=t.velocity,
        is_emerging=t.is_emerging,
        avg_sentiment=t.avg_sentiment,
        top_terms=t.top_terms or [],
        tickers=t.tickers or [],
        example_post_ids=t.example_post_ids or [],
    )


@router.get("", response_model=list[ThemeOut])
def list_themes(
    run_id: int | None = Query(None, description="Defaults to the latest run"),
    emerging_only: bool = Query(False),
    session: Session = Depends(get_session),
) -> list[ThemeOut]:
    return [_serialize(t) for t in queries.themes(session, run_id, emerging_only)]
