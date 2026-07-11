"""LLM analysis service: structured post reads via mock or live backends."""

from __future__ import annotations

from app.config import settings
from app.core import get_logger
from app.services.llm.base import LLMBackend
from app.services.llm.mock_backend import MockLLMBackend
from app.services.llm.schemas import LLMAnalysis, SentimentBreakdown

log = get_logger(__name__)


def get_llm_backend(backend: str | None = None) -> LLMBackend:
    """Factory: return the configured LLM backend (mock by default)."""
    choice = (backend or settings.llm_backend).lower()
    if choice == "live":
        from app.services.llm.live_backends import (
            AnthropicLLMBackend,
            OpenAILLMBackend,
        )

        if settings.llm_provider == "openai":
            log.info("llm.backend.selected", backend="live", provider="openai")
            return OpenAILLMBackend()
        log.info("llm.backend.selected", backend="live", provider="anthropic")
        return AnthropicLLMBackend()
    log.info("llm.backend.selected", backend="mock")
    return MockLLMBackend()


__all__ = [
    "LLMAnalysis",
    "LLMBackend",
    "MockLLMBackend",
    "SentimentBreakdown",
    "get_llm_backend",
]
