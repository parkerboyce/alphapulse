"""Read-side queries shared by the API and dashboard.

Thin, typed accessors over the ORM so presentation layers never build SQL
directly. Returns plain dicts/ORM rows ready for serialization.
"""

from __future__ import annotations

from sqlalchemy import asc, desc, func, select
from sqlalchemy.orm import Session, joinedload

from app.models import (
    Analysis,
    NewsArticle,
    Opportunity,
    PipelineRun,
    RedditPost,
    ThemeSnapshot,
    Ticker,
    TickerStat,
)


def latest_run(session: Session) -> PipelineRun | None:
    return session.scalar(select(PipelineRun).order_by(desc(PipelineRun.id)).limit(1))


def _resolve_run_id(session: Session, run_id: int | None) -> int | None:
    if run_id is not None:
        return run_id
    run = latest_run(session)
    return run.id if run else None


def top_opportunities(
    session: Session, run_id: int | None = None, limit: int = 20
) -> list[Opportunity]:
    """Highest-scoring opportunities, defaulting to the most recent run."""
    if run_id is None:
        run = latest_run(session)
        if run is None:
            return []
        run_id = run.id
    stmt = (
        select(Opportunity)
        .options(joinedload(Opportunity.ticker))
        .where(Opportunity.run_id == run_id)
        .order_by(desc(Opportunity.score))
        .limit(limit)
    )
    return list(session.scalars(stmt).all())


def supporting_posts(session: Session, post_ids: list[int]) -> list[RedditPost]:
    if not post_ids:
        return []
    stmt = select(RedditPost).where(RedditPost.id.in_(post_ids))
    return list(session.scalars(stmt).all())


def theme_counts(session: Session, run_id: int | None = None) -> dict[str, int]:
    """Aggregate theme frequency across a run's opportunities."""
    counts: dict[str, int] = {}
    for opp in top_opportunities(session, run_id=run_id, limit=1000):
        for theme in opp.themes or []:
            counts[theme] = counts.get(theme, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: kv[1], reverse=True))


def themes(
    session: Session, run_id: int | None = None, emerging_only: bool = False
) -> list[ThemeSnapshot]:
    """Theme snapshots for a run (defaults to latest), largest first."""
    rid = _resolve_run_id(session, run_id)
    if rid is None:
        return []
    stmt = select(ThemeSnapshot).where(ThemeSnapshot.run_id == rid)
    if emerging_only:
        stmt = stmt.where(ThemeSnapshot.is_emerging.is_(True))
    stmt = stmt.order_by(desc(ThemeSnapshot.is_emerging), desc(ThemeSnapshot.size))
    return list(session.scalars(stmt).all())


def top_velocity(session: Session, run_id: int | None = None, limit: int = 20) -> list[TickerStat]:
    """Tickers ranked by run-over-run mention velocity for a run."""
    rid = _resolve_run_id(session, run_id)
    if rid is None:
        return []
    stmt = (
        select(TickerStat)
        .options(joinedload(TickerStat.ticker))
        .where(TickerStat.run_id == rid)
        .order_by(desc(TickerStat.velocity_score))
        .limit(limit)
    )
    return list(session.scalars(stmt).all())


def ticker_history(session: Session, symbol: str, limit: int = 50) -> list[TickerStat]:
    """Mention time series for one symbol across runs (oldest → newest)."""
    ticker = session.scalar(select(Ticker).where(Ticker.symbol == symbol.upper()))
    if ticker is None:
        return []
    stmt = (
        select(TickerStat)
        .where(TickerStat.ticker_id == ticker.id)
        .order_by(asc(TickerStat.run_id))
        .limit(limit)
    )
    return list(session.scalars(stmt).all())


def news(
    session: Session,
    run_id: int | None = None,
    symbol: str | None = None,
    limit: int = 50,
) -> list[NewsArticle]:
    """Recent news for a run (defaults to latest), optionally filtered by symbol."""
    rid = _resolve_run_id(session, run_id)
    if rid is None:
        return []
    stmt = (
        select(NewsArticle)
        .where(NewsArticle.run_id == rid)
        .order_by(desc(NewsArticle.published_at))
    )
    rows = session.scalars(stmt).all()
    if symbol:
        sym = symbol.upper()
        rows = [a for a in rows if sym in (a.tickers or [])]
    return list(rows[:limit])


def run_history(session: Session, limit: int = 20) -> list[PipelineRun]:
    stmt = select(PipelineRun).order_by(desc(PipelineRun.id)).limit(limit)
    return list(session.scalars(stmt).all())


def stats(session: Session) -> dict[str, int]:
    """Corpus-wide counts for the overview page."""
    return {
        "posts": session.scalar(select(func.count()).select_from(RedditPost)) or 0,
        "analyses": session.scalar(select(func.count()).select_from(Analysis)) or 0,
        "tickers": session.scalar(select(func.count()).select_from(Ticker)) or 0,
        "opportunities": session.scalar(select(func.count()).select_from(Opportunity)) or 0,
        "runs": session.scalar(select(func.count()).select_from(PipelineRun)) or 0,
    }
