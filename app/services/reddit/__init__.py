"""Reddit ingestion service: backends, extraction, filtering, credibility."""

from __future__ import annotations

from app.config import settings
from app.core import get_logger
from app.services.reddit.base import RedditBackend
from app.services.reddit.classifier import classify_content
from app.services.reddit.credibility import CredibilityResult, score_author
from app.services.reddit.filters import is_bot, is_spam, spam_probability
from app.services.reddit.mock_backend import MockRedditBackend
from app.services.reddit.schemas import RawAuthor, RawComment, RawPost
from app.services.reddit.ticker_extraction import (
    classify_symbol,
    extract_tickers,
)

log = get_logger(__name__)


def get_reddit_backend(backend: str | None = None) -> RedditBackend:
    """Factory: return the configured Reddit backend.

    Defaults to ``settings.reddit_backend``. The live backend is imported lazily
    so the mock path never needs PRAW.
    """
    choice = (backend or settings.reddit_backend).lower()
    if choice == "live":
        from app.services.reddit.praw_backend import PrawRedditBackend

        log.info("reddit.backend.selected", backend="live")
        return PrawRedditBackend()
    log.info("reddit.backend.selected", backend="mock")
    return MockRedditBackend()


__all__ = [
    "CredibilityResult",
    "MockRedditBackend",
    "RawAuthor",
    "RawComment",
    "RawPost",
    "RedditBackend",
    "classify_content",
    "classify_symbol",
    "extract_tickers",
    "get_reddit_backend",
    "is_bot",
    "is_spam",
    "score_author",
    "spam_probability",
]
