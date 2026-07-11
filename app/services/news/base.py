"""News backend interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.services.news.schemas import NewsArticle


class NewsBackend(ABC):
    """Abstract source of financial news for a symbol."""

    name: str = "base"

    @abstractmethod
    def fetch_for_ticker(self, symbol: str, limit: int) -> list[NewsArticle]:
        """Return up to ``limit`` recent articles mentioning ``symbol``."""
        raise NotImplementedError
