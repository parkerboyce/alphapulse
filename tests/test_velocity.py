"""Cross-run mention velocity."""

from __future__ import annotations

from datetime import UTC, datetime

from app.database.base import utcnow
from app.models import PipelineRun, Ticker, TickerStat
from app.models.enums import RunStatus, Stance
from app.pipelines.velocity import compute_and_store_velocity
from app.services.scoring import PostSignal
from sqlalchemy import select


def _sig(post_id: int, author: str) -> PostSignal:
    return PostSignal(
        post_id=post_id,
        stance=Stance.BULLISH,
        confidence=0.7,
        bullish=0.8,
        bearish=0.1,
        conviction=0.6,
        quality_score=70.0,
        credibility=60.0,
        upvotes=100,
        num_comments=10,
        posted_at=datetime.now(UTC),
        author=author,
    )


def _run(session, status=RunStatus.SUCCESS) -> PipelineRun:
    run = PipelineRun(started_at=utcnow(), status=status.value)
    session.add(run)
    session.flush()
    return run


def test_velocity_first_run_has_no_history(session):
    run = _run(session)
    ticker = Ticker(symbol="AAA")
    session.add(ticker)
    session.flush()

    scores = compute_and_store_velocity(
        session, run.id, {"AAA": [_sig(1, "u1"), _sig(2, "u2")]}, {"AAA": ticker.id}
    )
    session.flush()
    assert scores["AAA"] > 0
    stat = session.scalar(select(TickerStat).where(TickerStat.run_id == run.id))
    assert stat.mentions == 2
    assert stat.prev_mentions == 0
    assert stat.unique_authors == 2


def test_velocity_reflects_growth_across_runs(session):
    ticker = Ticker(symbol="BBB")
    session.add(ticker)
    session.flush()

    run1 = _run(session)
    compute_and_store_velocity(session, run1.id, {"BBB": [_sig(1, "u1")]}, {"BBB": ticker.id})
    session.flush()

    run2 = _run(session)
    compute_and_store_velocity(
        session,
        run2.id,
        {"BBB": [_sig(2, "u1"), _sig(3, "u2"), _sig(4, "u3")]},
        {"BBB": ticker.id},
    )
    session.flush()

    stat2 = session.scalar(
        select(TickerStat).where(TickerStat.run_id == run2.id, TickerStat.ticker_id == ticker.id)
    )
    assert stat2.prev_mentions == 1
    assert stat2.mentions == 3
    assert stat2.delta == 2
    assert stat2.velocity == 3.0  # 3 / 1
