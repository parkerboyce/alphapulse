"""Deterministic mock news backend.

Generates reproducible, catalyst-bearing headlines per symbol with a directional
lean, so the Reddit↔news corroboration path runs and is testable with zero keys.
Leans for the well-known mock tickers are curated to line up with the mock Reddit
theses (so corroboration is meaningful in demos); others are seeded.
"""

from __future__ import annotations

import hashlib
import random
from datetime import UTC, datetime, timedelta

from app.models.enums import Stance
from app.services.news.base import NewsBackend
from app.services.news.schemas import NewsArticle

_SOURCES = ["Reuters", "Bloomberg", "CNBC", "WSJ", "Barron's", "Seeking Alpha"]

# Curated leans matching the mock Reddit templates (see reddit/mock_backend).
_CURATED_LEAN: dict[str, Stance] = {
    "NVDA": Stance.BULLISH,
    "MSTR": Stance.BULLISH,
    "NBIS": Stance.BULLISH,
    "IWM": Stance.BULLISH,
    "LMT": Stance.BULLISH,
    "RTX": Stance.BULLISH,
    "SMCI": Stance.BULLISH,
    "BTC": Stance.BULLISH,
    "ETH": Stance.BULLISH,
    "PLTR": Stance.BULLISH,
    "AAPL": Stance.BEARISH,
}

_BULL_HEADLINES = [
    "{sym} raises guidance as demand accelerates",
    "Analysts lift {sym} targets on strong datacenter backlog",
    "{sym} breaks out to new highs on earnings beat",
    "Institutional buyers pile into {sym} ahead of catalyst",
    "{sym} momentum builds as growth outlook improves",
]
_BEAR_HEADLINES = [
    "{sym} slides after analyst downgrade on valuation",
    "{sym} guidance disappoints, shares under pressure",
    "Concerns mount over {sym} margins and competition",
    "{sym} faces headwinds as demand softens",
    "Investors trim {sym} on macro and rate worries",
]
_NEUTRAL_HEADLINES = [
    "{sym} in focus ahead of earnings",
    "What to watch for {sym} this week",
    "{sym} trades sideways as investors await catalysts",
]


def _seed(symbol: str) -> int:
    return int(hashlib.sha256(f"news:{symbol.upper()}".encode()).hexdigest(), 16) % (2**32)


class MockNewsBackend(NewsBackend):
    name = "mock"

    def fetch_for_ticker(self, symbol: str, limit: int) -> list[NewsArticle]:
        sym = symbol.upper()
        rng = random.Random(_seed(sym))
        base_lean = _CURATED_LEAN.get(sym, rng.choice(list(Stance)))
        now = datetime.now(UTC)

        articles: list[NewsArticle] = []
        for i in range(limit):
            # Mostly aligned with the base lean, with occasional dissent (noise).
            roll = rng.random()
            if roll < 0.7:
                lean = base_lean
            elif roll < 0.9:
                lean = Stance.NEUTRAL
            else:
                lean = Stance.BEARISH if base_lean == Stance.BULLISH else Stance.BULLISH

            pool = {
                Stance.BULLISH: _BULL_HEADLINES,
                Stance.BEARISH: _BEAR_HEADLINES,
                Stance.NEUTRAL: _NEUTRAL_HEADLINES,
            }[lean]
            title = rng.choice(pool).format(sym=sym)
            articles.append(
                NewsArticle(
                    external_id=f"{sym}-{_seed(sym)}-{i}",
                    source=rng.choice(_SOURCES),
                    title=title,
                    summary=title + ".",
                    url=f"https://news.example/{sym.lower()}/{i}",
                    published_at=now - timedelta(hours=rng.randint(1, 48)),
                    tickers=[sym],
                    lean=lean,
                )
            )
        return articles
