"""Pipeline runs and the opportunities they surface."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base, TimestampMixin
from app.models.enums import RunStatus, Stance
from app.models.market import Ticker


class PipelineRun(Base, TimestampMixin):
    """One execution of the core collect→analyze→score pipeline."""

    __tablename__ = "pipeline_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(String(16), default=RunStatus.RUNNING.value)

    posts_collected: Mapped[int] = mapped_column(Integer, default=0)
    posts_kept: Mapped[int] = mapped_column(Integer, default=0)
    tickers_found: Mapped[int] = mapped_column(Integer, default=0)
    analyses_created: Mapped[int] = mapped_column(Integer, default=0)
    opportunities_created: Mapped[int] = mapped_column(Integer, default=0)
    # Phase 2 counters
    duplicate_clusters: Mapped[int] = mapped_column(Integer, default=0)
    themes_detected: Mapped[int] = mapped_column(Integer, default=0)
    emerging_themes: Mapped[int] = mapped_column(Integer, default=0)
    news_articles: Mapped[int] = mapped_column(Integer, default=0)
    notes: Mapped[str] = mapped_column(Text, default="")

    opportunities: Mapped[list[Opportunity]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )


class Opportunity(Base, TimestampMixin):
    """A scored, ticker-level opportunity aggregated from a run's analyses."""

    __tablename__ = "opportunities"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("pipeline_runs.id"), index=True)
    run: Mapped[PipelineRun] = relationship(back_populates="opportunities")

    ticker_id: Mapped[int] = mapped_column(ForeignKey("tickers.id"), index=True)
    ticker: Mapped[Ticker] = relationship()

    score: Mapped[float] = mapped_column(Float, default=0.0, index=True)  # 0-100 master
    components: Mapped[dict] = mapped_column(JSON, default=dict)  # weighted breakdown

    stance: Mapped[str] = mapped_column(String(16), default=Stance.NEUTRAL.value)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    summary: Mapped[str] = mapped_column(Text, default="")
    catalysts: Mapped[list] = mapped_column(JSON, default=list)
    risks: Mapped[list] = mapped_column(JSON, default=list)
    themes: Mapped[list] = mapped_column(JSON, default=list)

    num_mentions: Mapped[int] = mapped_column(Integer, default=0)
    supporting_post_ids: Mapped[list] = mapped_column(JSON, default=list)

    # --- Market context (Phase 3) ---
    technical_score: Mapped[float | None] = mapped_column(Float, nullable=True)  # 0-100
    fundamental_score: Mapped[float | None] = mapped_column(Float, nullable=True)  # 0-100
    sector: Mapped[str | None] = mapped_column(String(64), nullable=True)
    price: Mapped[float | None] = mapped_column(Float, nullable=True)
    entry: Mapped[float | None] = mapped_column(Float, nullable=True)
    stop_loss: Mapped[float | None] = mapped_column(Float, nullable=True)
    target_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    market: Mapped[dict] = mapped_column(JSON, default=dict)  # indicators + fundamentals

    # --- News corroboration (Phase 4) ---
    news_score: Mapped[float | None] = mapped_column(Float, nullable=True)  # 0-100
    news_count: Mapped[int] = mapped_column(Integer, default=0)
    news_corroborates: Mapped[bool] = mapped_column(Boolean, default=False)
    shared_catalysts: Mapped[list] = mapped_column(JSON, default=list)
    supporting_news: Mapped[list] = mapped_column(JSON, default=list)

    # --- ML return predictions (Phase 5) ---
    ml_prediction: Mapped[dict] = mapped_column(JSON, default=dict)  # {horizon: pred_return}
