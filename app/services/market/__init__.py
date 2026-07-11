"""Market data service: OHLCV, technicals, fundamentals (mock or live).

NOTE: this package intentionally does NOT import the scoring layer, to keep the
import graph acyclic (scoring imports market schemas). The glue that turns market
data into scores lives in :mod:`app.services.market.context`.
"""

from __future__ import annotations

from app.config import settings
from app.core import get_logger
from app.services.market.base import MarketBackend
from app.services.market.indicators import compute_technicals
from app.services.market.mock_backend import MockMarketBackend
from app.services.market.schemas import (
    Fundamentals,
    MarketContext,
    MarketSnapshot,
    OHLCVBar,
    Technicals,
    TradeLevels,
)

log = get_logger(__name__)

_CACHE: dict[str, MarketBackend] = {}


def get_market_backend(backend: str | None = None) -> MarketBackend:
    """Factory: return the configured market backend (cached)."""
    choice = (backend or settings.market_backend).lower()
    if choice in _CACHE:
        return _CACHE[choice]
    if choice == "live":
        from app.services.market.yfinance_backend import YFinanceMarketBackend

        be: MarketBackend = YFinanceMarketBackend()
    else:
        be = MockMarketBackend()
    log.info("market.backend.selected", backend=be.name)
    _CACHE[choice] = be
    return be


__all__ = [
    "Fundamentals",
    "MarketBackend",
    "MarketContext",
    "MarketSnapshot",
    "MockMarketBackend",
    "OHLCVBar",
    "Technicals",
    "TradeLevels",
    "compute_technicals",
    "get_market_backend",
]
