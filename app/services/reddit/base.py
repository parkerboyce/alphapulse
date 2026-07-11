"""Reddit backend interface.

A backend fetches raw posts for a subreddit. The pipeline depends only on this
protocol, so swapping mock ↔ live (or a future provider) is a config change.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.services.reddit.schemas import RawPost


class RedditBackend(ABC):
    """Abstract source of Reddit submissions."""

    name: str = "base"

    @abstractmethod
    def fetch_new(self, subreddit: str, limit: int) -> list[RawPost]:
        """Return up to ``limit`` recent posts from ``subreddit``."""
        raise NotImplementedError
