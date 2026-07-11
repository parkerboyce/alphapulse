"""LLM analysis of a single post."""

from __future__ import annotations

from sqlalchemy import JSON, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base, TimestampMixin
from app.models.enums import Stance
from app.models.reddit import RedditPost


class Analysis(Base, TimestampMixin):
    """Structured LLM read of one post: thesis, sentiment, catalysts, quality."""

    __tablename__ = "analyses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    post_id: Mapped[int] = mapped_column(ForeignKey("reddit_posts.id"), unique=True, index=True)
    post: Mapped[RedditPost] = relationship()

    summary: Mapped[str] = mapped_column(Text, default="")
    stance: Mapped[str] = mapped_column(String(16), default=Stance.NEUTRAL.value)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)  # 0-1

    # Sentiment breakdown (0-1 each unless noted)
    sentiment_bullish: Mapped[float] = mapped_column(Float, default=0.0)
    sentiment_bearish: Mapped[float] = mapped_column(Float, default=0.0)
    sentiment_neutral: Mapped[float] = mapped_column(Float, default=0.0)
    conviction: Mapped[float] = mapped_column(Float, default=0.0)
    urgency: Mapped[float] = mapped_column(Float, default=0.0)
    emotion: Mapped[str] = mapped_column(String(32), default="neutral")

    horizon: Mapped[str] = mapped_column(String(32), default="unknown")
    catalysts: Mapped[list] = mapped_column(JSON, default=list)
    risks: Mapped[list] = mapped_column(JSON, default=list)
    industries: Mapped[list] = mapped_column(JSON, default=list)
    themes: Mapped[list] = mapped_column(JSON, default=list)
    key_metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    reasoning: Mapped[str] = mapped_column(Text, default="")

    quality_score: Mapped[float] = mapped_column(Float, default=0.0)  # 0-100
    model_name: Mapped[str] = mapped_column(String(64), default="mock")
