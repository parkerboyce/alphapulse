"""Opportunity endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.schemas import OpportunityOut
from app.database import get_session
from app.models import Opportunity
from app.services import queries

router = APIRouter(prefix="/opportunities", tags=["opportunities"])


def _serialize(opp: Opportunity) -> OpportunityOut:
    components = dict(opp.components or {})
    raw = components.pop("_raw", {}) if isinstance(components, dict) else {}
    return OpportunityOut(
        id=opp.id,
        ticker=opp.ticker.symbol,
        asset_type=opp.ticker.asset_type,
        score=opp.score,
        stance=opp.stance,
        confidence=opp.confidence,
        summary=opp.summary,
        catalysts=opp.catalysts or [],
        risks=opp.risks or [],
        themes=opp.themes or [],
        num_mentions=opp.num_mentions,
        components={k: v for k, v in components.items() if isinstance(v, (int, float))},
        raw_components=raw if isinstance(raw, dict) else {},
        supporting_post_ids=opp.supporting_post_ids or [],
        technical_score=opp.technical_score,
        fundamental_score=opp.fundamental_score,
        sector=opp.sector,
        price=opp.price,
        entry=opp.entry,
        stop_loss=opp.stop_loss,
        target_price=opp.target_price,
        market=opp.market or {},
        news_score=opp.news_score,
        news_count=opp.news_count,
        news_corroborates=opp.news_corroborates,
        shared_catalysts=opp.shared_catalysts or [],
        supporting_news=opp.supporting_news or [],
        ml_prediction=opp.ml_prediction or {},
    )


@router.get("", response_model=list[OpportunityOut])
def list_opportunities(
    run_id: int | None = Query(None, description="Defaults to the latest run"),
    limit: int = Query(20, ge=1, le=200),
    session: Session = Depends(get_session),
) -> list[OpportunityOut]:
    return [_serialize(o) for o in queries.top_opportunities(session, run_id=run_id, limit=limit)]
