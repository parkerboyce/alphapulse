"""Ticker extraction from free text.

Phase 1 uses a precision-oriented regex pass:
  * ``$TICKER`` cashtags are always accepted.
  * Bare 1-5 letter uppercase tokens are accepted only if they are NOT common
    English words / Reddit slang, or if they're on a curated known-symbol list.

The LLM pass (llm service) can add tickers the regex misses; those are tagged
with ``MentionSource.LLM`` so the two sources stay distinguishable.
"""

from __future__ import annotations

import re

from app.models.enums import AssetType

# Curated high-signal symbols — accepted even without a leading '$'.
KNOWN_EQUITIES: set[str] = {
    "AAPL",
    "MSFT",
    "GOOGL",
    "GOOG",
    "AMZN",
    "META",
    "NVDA",
    "TSLA",
    "AMD",
    "NFLX",
    "AVGO",
    "SMCI",
    "MU",
    "INTC",
    "QCOM",
    "ARM",
    "PLTR",
    "NBIS",
    "MSTR",
    "COIN",
    "HOOD",
    "SOFI",
    "LMT",
    "RTX",
    "NOC",
    "GD",
    "BA",
    "JPM",
    "BAC",
    "GS",
    "V",
    "MA",
    "SPY",
    "QQQ",
    "IWM",
    "DIA",
    "VTI",
    "XOM",
    "CVX",
    "OXY",
    "UNH",
    "LLY",
    "NVO",
    "CRM",
    "ORCL",
    "ADBE",
    "UBER",
    "ABNB",
    "SHOP",
    "SNOW",
    "NET",
    "DDOG",
    "CRWD",
    "PANW",
}

# AlphaPulse is an EQUITIES-ONLY system. Crypto symbols are never treated as
# tickers — this blocklist excludes them even when written as a cashtag ($BTC).
CRYPTO_BLOCKLIST: set[str] = {
    "BTC",
    "ETH",
    "SOL",
    "XRP",
    "DOGE",
    "ADA",
    "AVAX",
    "LINK",
    "DOT",
    "MATIC",
    "LTC",
    "BCH",
    "UNI",
    "ATOM",
    "USDT",
    "USDC",
    "BNB",
    "TRX",
}

# Uppercase tokens that look like tickers but almost never are.
_STOPWORDS: set[str] = {
    "A",
    "I",
    "AI",
    "AN",
    "AND",
    "ARE",
    "AS",
    "AT",
    "BE",
    "BUY",
    "BY",
    "CEO",
    "CFO",
    "DD",
    "DO",
    "EPS",
    "ER",
    "ETF",
    "EU",
    "FED",
    "FOMO",
    "FOR",
    "FUD",
    "GDP",
    "GO",
    "IMO",
    "IPO",
    "IRA",
    "IS",
    "IT",
    "ITM",
    "IV",
    "LFG",
    "LOL",
    "MACD",
    "ME",
    "MOON",
    "NFA",
    "NO",
    "NOT",
    "OF",
    "OK",
    "ON",
    "OP",
    "OR",
    "OTM",
    "P",
    "PE",
    "PM",
    "PR",
    "PT",
    "RSI",
    "SEC",
    "SO",
    "TA",
    "TL",
    "TO",
    "TOS",
    "UP",
    "US",
    "USA",
    "USD",
    "VS",
    "WSB",
    "YOLO",
    "YOU",
    "YOUR",
    "ATH",
    "ATL",
    "HODL",
    "REKT",
    "BTFD",
    "EOD",
    "EOW",
    "AH",
    "GG",
    "THE",
    "THIS",
    "THAT",
    "WITH",
    "FROM",
    "WILL",
    "CALL",
    "PUTS",
    "LONG",
    "OI",
    "COVID",
    "NYSE",
    "NASDAQ",
    "ROIC",
    "ROE",
    "FCF",
    "EV",
    "EBITDA",
}

_CASHTAG = re.compile(r"\$([A-Za-z]{1,5})\b")
_BARE = re.compile(r"\b([A-Z]{1,5})\b")


def classify_symbol(symbol: str) -> AssetType:
    """Best-effort asset-type tag for a symbol (equities-only universe)."""
    s = symbol.upper()
    if s in {"SPY", "QQQ", "IWM", "DIA", "VTI"}:
        return AssetType.ETF
    return AssetType.EQUITY


def extract_tickers(text: str) -> set[str]:
    """Return the set of uppercase EQUITY symbols referenced in ``text``.

    Crypto symbols are excluded (equities-only system), even as cashtags.
    """
    if not text:
        return set()

    found: set[str] = set()

    # 1) Cashtags: trusted, but crypto is filtered out below.
    for m in _CASHTAG.finditer(text):
        found.add(m.group(1).upper())

    # 2) Bare uppercase tokens: only known equity symbols (avoids false positives
    #    on ALL-CAPS words). The LLM pass handles the long tail.
    for m in _BARE.finditer(text):
        tok = m.group(1)
        if tok in KNOWN_EQUITIES and tok not in _STOPWORDS:
            found.add(tok)

    return {t for t in found if t not in _STOPWORDS and t not in CRYPTO_BLOCKLIST}
