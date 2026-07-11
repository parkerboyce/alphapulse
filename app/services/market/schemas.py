"""Market-domain DTOs: OHLCV bars, snapshots, technicals, fundamentals.

Backend-agnostic (mock and yfinance emit these). Kept separate from the ORM so
the ingestion boundary stays clean and testable.
"""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field


class OHLCVBar(BaseModel):
    day: date
    open: float
    high: float
    low: float
    close: float
    volume: float


class MarketSnapshot(BaseModel):
    """Point-in-time market state for a symbol."""

    symbol: str
    price: float = 0.0
    sector: str = "Unknown"
    market_cap: float = 0.0
    beta: float = 1.0
    week52_high: float = 0.0
    week52_low: float = 0.0
    volatility: float = 0.0  # annualized stdev of daily returns


class Technicals(BaseModel):
    """Computed technical indicators for a symbol."""

    price: float = 0.0
    sma_50: float = 0.0
    sma_200: float = 0.0
    ema_20: float = 0.0
    rsi_14: float = 50.0
    macd: float = 0.0
    macd_signal: float = 0.0
    macd_hist: float = 0.0
    adx_14: float = 0.0
    atr_14: float = 0.0
    bb_upper: float = 0.0
    bb_lower: float = 0.0
    vwap: float = 0.0
    ret_20d: float = 0.0  # 20-day return
    ret_60d: float = 0.0
    week52_position: float = 0.5  # 0 = at 52w low, 1 = at 52w high


class Fundamentals(BaseModel):
    """Fundamental metrics for a symbol (best-effort; may be partial)."""

    revenue_growth: float | None = None  # yoy, fraction
    eps_growth: float | None = None
    gross_margin: float | None = None
    operating_margin: float | None = None
    free_cash_flow: float | None = None
    total_debt: float | None = None
    total_cash: float | None = None
    pe: float | None = None
    ps: float | None = None
    ev_ebitda: float | None = None
    roe: float | None = None
    roic: float | None = None


class TradeLevels(BaseModel):
    """Direction-aware entry / stop / target derived from price + ATR."""

    entry: float = 0.0
    stop_loss: float = 0.0
    target_price: float = 0.0
    rr_ratio: float = 0.0  # reward : risk

    @property
    def is_valid(self) -> bool:
        return self.entry > 0 and self.stop_loss > 0 and self.target_price > 0


class MarketContext(BaseModel):
    """Everything the scorer/UI needs about a symbol for one run."""

    symbol: str
    snapshot: MarketSnapshot
    technicals: Technicals
    fundamentals: Fundamentals = Field(default_factory=Fundamentals)
    technical_score: float = 0.0  # 0-100
    fundamental_score: float = 0.0  # 0-100
    levels: TradeLevels = Field(default_factory=TradeLevels)
