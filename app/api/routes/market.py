"""On-demand market data endpoint (price, technicals, fundamentals, levels)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from app.models.enums import Stance
from app.services.market.context import build_market_context
from app.services.market.schemas import MarketContext

router = APIRouter(prefix="/market", tags=["market"])


@router.get("/{symbol}", response_model=MarketContext)
def get_market(
    symbol: str,
    stance: Stance = Query(Stance.BULLISH, description="Direction for trade levels"),
) -> MarketContext:
    """Compute a full market context for a symbol (mock or live backend)."""
    ctx = build_market_context(symbol.upper(), stance)
    if ctx is None:
        raise HTTPException(status_code=404, detail=f"No market data for {symbol}")
    return ctx
