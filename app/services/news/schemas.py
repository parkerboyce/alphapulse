"""News-domain DTOs."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from app.models.enums import Stance


class NewsArticle(BaseModel):
    """A financial-news item, backend-agnostic."""

    external_id: str
    source: str
    title: str
    summary: str = ""
    url: str = ""
    published_at: datetime
    tickers: list[str] = Field(default_factory=list)
    lean: Stance = Stance.NEUTRAL  # directional lean of the article


class Corroboration(BaseModel):
    """Result of matching a ticker's news against its Reddit stance."""

    symbol: str
    news_count: int = 0
    agreeing: int = 0  # articles whose lean matches the Reddit stance
    conflicting: int = 0
    shared_catalysts: list[str] = Field(default_factory=list)
    score: float = 0.0  # 0-100 corroboration strength
    corroborates: bool = False
    confidence_boost: float = 0.0  # additive uplift to opportunity confidence
    articles: list[NewsArticle] = Field(default_factory=list)
