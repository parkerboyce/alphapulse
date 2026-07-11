"""Deterministic mock market backend.

Generates a reproducible synthetic OHLCV series per symbol (seeded random walk
with a symbol-specific drift/vol), plus a plausible snapshot and fundamentals.
Lets the whole technical/fundamental scoring path run and be tested with zero
network. Swap ``MARKET_BACKEND=live`` for real yfinance data.
"""

from __future__ import annotations

import hashlib
import random
from datetime import date, timedelta

from app.services.market.base import MarketBackend
from app.services.market.schemas import Fundamentals, MarketSnapshot, OHLCVBar

_SECTORS = [
    "Technology",
    "Semiconductors",
    "Financials",
    "Energy",
    "Healthcare",
    "Defense",
    "Consumer",
    "Crypto",
    "Communication",
    "Industrials",
]


def _seed(symbol: str) -> int:
    return int(hashlib.sha256(symbol.upper().encode()).hexdigest(), 16) % (2**32)


class MockMarketBackend(MarketBackend):
    name = "mock"

    def get_history(self, symbol: str, days: int) -> list[OHLCVBar]:
        rng = random.Random(_seed(symbol))
        start_price = rng.uniform(15, 500)
        annual_drift = rng.uniform(-0.25, 0.55)
        annual_vol = rng.uniform(0.20, 0.75)
        mu = annual_drift / 252.0
        sigma = annual_vol / (252.0**0.5)

        today = date.today()
        bars: list[OHLCVBar] = []
        price = start_price
        for i in range(days):
            day = today - timedelta(days=days - 1 - i)
            ret = rng.gauss(mu, sigma)
            prev = price
            price = max(0.5, prev * (1.0 + ret))
            intraday = abs(rng.gauss(0, sigma)) * price
            high = max(prev, price) + intraday
            low = min(prev, price) - intraday
            low = max(0.1, low)
            bars.append(
                OHLCVBar(
                    day=day,
                    open=round(prev, 2),
                    high=round(high, 2),
                    low=round(low, 2),
                    close=round(price, 2),
                    volume=float(rng.randint(500_000, 50_000_000)),
                )
            )
        return bars

    def get_snapshot(self, symbol: str) -> MarketSnapshot:
        rng = random.Random(_seed(symbol) ^ 0xA5A5)
        bars = self.get_history(symbol, 252)
        closes = [b.close for b in bars]
        highs = [b.high for b in bars]
        lows = [b.low for b in bars]
        price = closes[-1]
        rets = [closes[i] / closes[i - 1] - 1 for i in range(1, len(closes))]
        vol = (sum((r - sum(rets) / len(rets)) ** 2 for r in rets) / len(rets)) ** 0.5
        return MarketSnapshot(
            symbol=symbol.upper(),
            price=round(price, 2),
            sector=_SECTORS[_seed(symbol) % len(_SECTORS)],
            market_cap=round(price * rng.uniform(1e7, 5e9), 0),
            beta=round(rng.uniform(0.4, 2.2), 2),
            week52_high=round(max(highs), 2),
            week52_low=round(min(lows), 2),
            volatility=round(vol * (252**0.5), 3),
        )

    def get_fundamentals(self, symbol: str) -> Fundamentals:
        rng = random.Random(_seed(symbol) ^ 0x5F5F)
        return Fundamentals(
            revenue_growth=round(rng.uniform(-0.15, 0.60), 3),
            eps_growth=round(rng.uniform(-0.30, 0.80), 3),
            gross_margin=round(rng.uniform(0.20, 0.80), 3),
            operating_margin=round(rng.uniform(-0.10, 0.45), 3),
            free_cash_flow=round(rng.uniform(-5e8, 3e10), 0),
            total_debt=round(rng.uniform(0, 5e10), 0),
            total_cash=round(rng.uniform(1e8, 6e10), 0),
            pe=round(rng.uniform(8, 90), 1),
            ps=round(rng.uniform(1, 30), 1),
            ev_ebitda=round(rng.uniform(5, 45), 1),
            roe=round(rng.uniform(-0.10, 0.55), 3),
            roic=round(rng.uniform(-0.05, 0.40), 3),
        )
