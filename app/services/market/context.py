"""Build a full :class:`MarketContext` for a symbol.

Glue between the market backend (data) and the scoring layer (technical /
fundamental ratings + trade levels). Kept out of ``market/__init__`` to avoid a
scoring↔market import cycle.
"""

from __future__ import annotations

from app.config import settings
from app.core import get_logger
from app.core.exceptions import UpstreamError
from app.models.enums import Stance
from app.services.market import compute_technicals, get_market_backend
from app.services.market.schemas import MarketContext, MarketSnapshot, Technicals
from app.services.scoring.market_score import (
    fundamental_score,
    technical_score,
    trade_levels,
)

log = get_logger(__name__)


def build_market_context(symbol: str, stance: Stance) -> MarketContext | None:
    """Fetch data + compute technical/fundamental scores and trade levels.

    Returns ``None`` if the backend can't supply data for the symbol (e.g. a
    non-tradable ticker); the scorer then simply omits the market components.
    """
    backend = get_market_backend()
    try:
        bars = backend.get_history(symbol, settings.market_history_days)
        snapshot = backend.get_snapshot(symbol)
        fundamentals = backend.get_fundamentals(symbol)
    except UpstreamError as exc:
        log.warning("market.context.unavailable", symbol=symbol, error=str(exc))
        return None
    except Exception as exc:
        log.warning("market.context.error", symbol=symbol, error=str(exc))
        return None

    technicals = compute_technicals(bars) if bars else Technicals(price=snapshot.price)
    if technicals.price == 0.0:
        technicals.price = snapshot.price

    tscore, _ = technical_score(technicals, stance)
    fscore, _ = fundamental_score(fundamentals)
    levels = trade_levels(technicals.price, technicals.atr_14, stance)

    return MarketContext(
        symbol=symbol.upper(),
        snapshot=snapshot or MarketSnapshot(symbol=symbol.upper()),
        technicals=technicals,
        fundamentals=fundamentals,
        technical_score=tscore,
        fundamental_score=fscore,
        levels=levels,
    )
