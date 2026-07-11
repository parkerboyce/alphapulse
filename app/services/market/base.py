"""Market backend interface.

A backend supplies OHLCV history, a point-in-time snapshot, and fundamentals.
The pipeline depends only on this protocol, so mock ↔ yfinance ↔ (future)
Polygon/Databento is a config change.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.services.market.schemas import Fundamentals, MarketSnapshot, OHLCVBar


class MarketBackend(ABC):
    """Abstract source of market data for a symbol."""

    name: str = "base"

    @abstractmethod
    def get_history(self, symbol: str, days: int) -> list[OHLCVBar]:
        """Return up to ``days`` of daily OHLCV bars, oldest → newest."""
        raise NotImplementedError

    @abstractmethod
    def get_snapshot(self, symbol: str) -> MarketSnapshot:
        """Return current price + descriptive metadata."""
        raise NotImplementedError

    @abstractmethod
    def get_fundamentals(self, symbol: str) -> Fundamentals:
        """Return best-effort fundamental metrics."""
        raise NotImplementedError
