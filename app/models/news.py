"""Persisted news articles (Phase 4)."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import JSON, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base, TimestampMixin
from app.models.enums import Stance


class NewsArticle(Base, TimestampMixin):
    """A news item collected during a run and matched to tickers."""

    __tablename__ = "news_articles"
    __table_args__ = (UniqueConstraint("run_id", "external_id", name="uq_news_run_external"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("pipeline_runs.id"), index=True)
    external_id: Mapped[str] = mapped_column(String(256), index=True)

    source: Mapped[str] = mapped_column(String(128), default="")
    title: Mapped[str] = mapped_column(String(512), default="")
    summary: Mapped[str] = mapped_column(Text, default="")
    url: Mapped[str] = mapped_column(String(1024), default="")
    published_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    lean: Mapped[str] = mapped_column(String(16), default=Stance.NEUTRAL.value)
    tickers: Mapped[list] = mapped_column(JSON, default=list)
