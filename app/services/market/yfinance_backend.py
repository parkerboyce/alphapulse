"""Live market backend via yfinance.

Constructed only when ``MARKET_BACKEND=live``. Imports yfinance lazily and maps
its frames/info dicts onto our DTOs. Interfaces for Polygon/Databento would
implement the same :class:`MarketBackend` protocol.
"""

from __future__ import annotations

from datetime import date

from app.core import get_logger
from app.core.exceptions import BackendNotAvailable, UpstreamError
from app.services.market.base import MarketBackend
from app.services.market.schemas import Fundamentals, MarketSnapshot, OHLCVBar

log = get_logger(__name__)


class YFinanceMarketBackend(MarketBackend):
    name = "live"

    def __init__(self) -> None:
        try:
            import yfinance  # noqa: F401
        except ImportError as exc:  # pragma: no cover - optional dep
            raise BackendNotAvailable(
                "yfinance not installed. Install with: pip install yfinance"
            ) from exc

    def get_history(self, symbol: str, days: int) -> list[OHLCVBar]:  # pragma: no cover - network
        import yfinance as yf

        try:
            period = f"{max(days + 10, 30)}d"
            df = yf.Ticker(symbol).history(period=period, interval="1d")
        except Exception as exc:
            raise UpstreamError(f"yfinance history failed for {symbol}: {exc}") from exc
        bars: list[OHLCVBar] = []
        for idx, row in df.tail(days).iterrows():
            bars.append(
                OHLCVBar(
                    day=idx.date() if hasattr(idx, "date") else date.today(),
                    open=float(row["Open"]),
                    high=float(row["High"]),
                    low=float(row["Low"]),
                    close=float(row["Close"]),
                    volume=float(row["Volume"]),
                )
            )
        return bars

    def get_snapshot(self, symbol: str) -> MarketSnapshot:  # pragma: no cover - network
        import yfinance as yf

        info = yf.Ticker(symbol).info or {}
        return MarketSnapshot(
            symbol=symbol.upper(),
            price=float(info.get("currentPrice") or info.get("regularMarketPrice") or 0.0),
            sector=str(info.get("sector") or "Unknown"),
            market_cap=float(info.get("marketCap") or 0.0),
            beta=float(info.get("beta") or 1.0),
            week52_high=float(info.get("fiftyTwoWeekHigh") or 0.0),
            week52_low=float(info.get("fiftyTwoWeekLow") or 0.0),
            volatility=0.0,
        )

    def get_fundamentals(self, symbol: str) -> Fundamentals:  # pragma: no cover - network
        import yfinance as yf

        info = yf.Ticker(symbol).info or {}

        def _f(key: str) -> float | None:
            v = info.get(key)
            return float(v) if v is not None else None

        return Fundamentals(
            revenue_growth=_f("revenueGrowth"),
            eps_growth=_f("earningsGrowth"),
            gross_margin=_f("grossMargins"),
            operating_margin=_f("operatingMargins"),
            free_cash_flow=_f("freeCashflow"),
            total_debt=_f("totalDebt"),
            total_cash=_f("totalCash"),
            pe=_f("trailingPE"),
            ps=_f("priceToSalesTrailing12Months"),
            ev_ebitda=_f("enterpriseToEbitda"),
            roe=_f("returnOnEquity"),
            roic=None,
        )
