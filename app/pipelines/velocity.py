"""Cross-run mention-velocity computation.

Turns per-run mention counts into an *acceleration* signal by comparing each
ticker against its count in the previous successful run. Persists a
:class:`TickerStat` row per ticker per run (the time series) and returns a
0-100 velocity score per symbol for the opportunity scorer.
"""

from __future__ import annotations

import math

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.models import PipelineRun, TickerStat
from app.models.enums import RunStatus
from app.services.scoring import PostSignal


def _log_norm(value: float, ceiling: float) -> float:
    if value <= 0:
        return 0.0
    return min(1.0, math.log1p(value) / math.log1p(ceiling))


def _velocity_score(mentions: int, prev_mentions: int) -> float:
    """Blend absolute presence with run-over-run growth → 0-100."""
    presence = _log_norm(mentions, ceiling=20)
    if prev_mentions <= 0:
        growth = 0.7 if mentions > 0 else 0.0  # newly-appearing = notable, not maxed
    else:
        ratio = mentions / prev_mentions
        growth = min(1.0, math.log1p(max(0.0, ratio - 1.0)) / math.log1p(3.0))  # 4x saturates
    return round(100.0 * (0.5 * presence + 0.5 * growth), 1)


def _previous_run_id(session: Session, current_run_id: int) -> int | None:
    stmt = (
        select(PipelineRun.id)
        .where(PipelineRun.id < current_run_id)
        .where(PipelineRun.status == RunStatus.SUCCESS.value)
        .order_by(desc(PipelineRun.id))
        .limit(1)
    )
    return session.scalar(stmt)


def compute_and_store_velocity(
    session: Session,
    run_id: int,
    signals: dict[str, list[PostSignal]],
    ticker_ids: dict[str, int],
) -> dict[str, float]:
    """Persist TickerStat rows for this run and return {symbol: velocity_score}."""
    prev_run_id = _previous_run_id(session, run_id)
    prev_counts: dict[int, int] = {}
    if prev_run_id is not None:
        rows = session.execute(
            select(TickerStat.ticker_id, TickerStat.mentions).where(
                TickerStat.run_id == prev_run_id
            )
        ).all()
        prev_counts = dict(rows)

    scores: dict[str, float] = {}
    for symbol, sigs in signals.items():
        tid = ticker_ids[symbol]
        mentions = len(sigs)
        prev = prev_counts.get(tid, 0)
        vscore = _velocity_score(mentions, prev)
        scores[symbol] = vscore

        net_sentiment = sum(s.bullish - s.bearish for s in sigs) / mentions
        session.add(
            TickerStat(
                run_id=run_id,
                ticker_id=tid,
                mentions=mentions,
                prev_mentions=prev,
                delta=mentions - prev,
                velocity=round(mentions / prev, 3) if prev > 0 else float(mentions),
                velocity_score=vscore,
                unique_authors=len({s.author for s in sigs if s.author}),
                avg_sentiment=round(net_sentiment, 3),
                avg_quality=round(sum(s.quality_score for s in sigs) / mentions, 1),
                avg_credibility=round(sum(s.credibility for s in sigs) / mentions, 1),
            )
        )
    return scores
