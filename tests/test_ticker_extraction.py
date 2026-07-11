"""Ticker extraction: precision on cashtags + known symbols, no false positives."""

from __future__ import annotations

from app.models.enums import AssetType
from app.services.reddit.ticker_extraction import classify_symbol, extract_tickers


def test_extracts_cashtags():
    assert "GME" in extract_tickers("I'm loading up on $GME and $amc")
    assert "AMC" in extract_tickers("I'm loading up on $GME and $amc")


def test_extracts_known_bare_symbols():
    found = extract_tickers("NVDA and MSTR look strong")
    assert {"NVDA", "MSTR"} <= found


def test_crypto_is_excluded_equities_only():
    # Equities-only system: crypto is never a ticker, even as a cashtag.
    found = extract_tickers("NVDA looks strong, also BTC and $ETH")
    assert "NVDA" in found
    assert "BTC" not in found
    assert "ETH" not in found


def test_ignores_common_words_and_slang():
    found = extract_tickers("THE CEO said IT IS a BUY and I AM long, DD incoming, YOLO")
    # None of these all-caps words are tickers.
    assert found == set() or found <= {"BUY"}  # BUY is in stopwords → excluded
    assert "THE" not in found
    assert "CEO" not in found
    assert "YOLO" not in found


def test_unknown_bare_symbol_not_extracted():
    # Precision: an unknown all-caps token is left to the LLM pass.
    assert "ZXQW" not in extract_tickers("ZXQW is my secret pick")


def test_classify_symbol():
    assert classify_symbol("SPY") == AssetType.ETF
    assert classify_symbol("NVDA") == AssetType.EQUITY


def test_empty_text():
    assert extract_tickers("") == set()
