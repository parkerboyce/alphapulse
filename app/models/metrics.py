"""Phase 2 time-series artifacts: per-run ticker stats and theme snapshots.

These give AlphaPulse memory *across* runs — mention velocity (acceleration) and
emerging-theme growth — rather than only per-run snapshots.
"""

from __future__ import annotations

from sqlalchemy import (
    JSON,
    Boolean,
    Float,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base, TimestampMixin
from app.models.market import Ticker


class TickerStat(Base, TimestampMixin):
    """Per-(run, ticker) aggregates + run-over-run mention velocity."""

    __tablename__ = "ticker_stats"
    __table_args__ = (UniqueConstraint("run_id", "ticker_id", name="uq_ticker_stat_run_ticker"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("pipeline_runs.id"), index=True)
    ticker_id: Mapped[int] = mapped_column(ForeignKey("tickers.id"), index=True)
    ticker: Mapped[Ticker] = relationship()

    mentions: Mapped[int] = mapped_column(Integer, default=0)
    prev_mentions: Mapped[int] = mapped_column(Integer, default=0)
    delta: Mapped[int] = mapped_column(Integer, default=0)  # mentions - prev_mentions
    velocity: Mapped[float] = mapped_column(Float, default=0.0)  # ratio vs prev (1.0 = flat)
    velocity_score: Mapped[float] = mapped_column(Float, default=0.0)  # 0-100 normalized

    unique_authors: Mapped[int] = mapped_column(Integer, default=0)
    avg_sentiment: Mapped[float] = mapped_column(Float, default=0.0)  # net bull-bear, -1..1
    avg_quality: Mapped[float] = mapped_column(Float, default=0.0)  # 0-100
    avg_credibility: Mapped[float] = mapped_column(Float, default=0.0)  # 0-100


class ThemeSnapshot(Base, TimestampMixin):
    """A discussion theme detected in a run, with growth vs the prior run."""

    __tablename__ = "theme_snapshots"
    __table_args__ = (UniqueConstraint("run_id", "label", name="uq_theme_run_label"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("pipeline_runs.id"), index=True)

    label: Mapped[str] = mapped_column(String(128), index=True)
    size: Mapped[int] = mapped_column(Integer, default=0)  # posts in cluster
    prev_size: Mapped[int] = mapped_column(Integer, default=0)
    velocity: Mapped[float] = mapped_column(Float, default=0.0)  # size / prev_size
    is_emerging: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    avg_sentiment: Mapped[float] = mapped_column(Float, default=0.0)  # net bull-bear

    top_terms: Mapped[list] = mapped_column(JSON, default=list)
    tickers: Mapped[list] = mapped_column(JSON, default=list)
    example_post_ids: Mapped[list] = mapped_column(JSON, default=list)
