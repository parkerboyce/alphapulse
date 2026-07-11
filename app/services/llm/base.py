"""LLM backend interface for post analysis."""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.services.llm.schemas import LLMAnalysis
from app.services.reddit.schemas import RawPost


class LLMBackend(ABC):
    """Turns a raw post (+ any pre-extracted tickers) into structured analysis."""

    name: str = "base"

    @abstractmethod
    def analyze_post(self, post: RawPost, seed_tickers: list[str]) -> LLMAnalysis:
        """Analyze a single post and return structured output."""
        raise NotImplementedError
