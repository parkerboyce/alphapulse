"""News service: fetch financial news and corroborate Reddit theses."""

from __future__ import annotations

from app.config import settings
from app.core import get_logger
from app.services.news.base import NewsBackend
from app.services.news.corroboration import corroborate
from app.services.news.mock_backend import MockNewsBackend
from app.services.news.schemas import Corroboration, NewsArticle

log = get_logger(__name__)


def get_news_backend(backend: str | None = None) -> NewsBackend:
    """Factory: return the configured news backend (mock by default)."""
    choice = (backend or settings.news_backend).lower()
    if choice == "live":
        from app.services.news.live_backend import NewsAPIBackend

        log.info("news.backend.selected", backend="live")
        return NewsAPIBackend()
    log.info("news.backend.selected", backend="mock")
    return MockNewsBackend()


__all__ = [
    "Corroboration",
    "MockNewsBackend",
    "NewsArticle",
    "NewsBackend",
    "corroborate",
    "get_news_backend",
]
