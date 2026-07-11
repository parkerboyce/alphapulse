"""Mock market backend + market context building."""

from __future__ import annotations

from app.models.enums import Stance
from app.services.market import MockMarketBackend, get_market_backend
from app.services.market.context import build_market_context


def test_mock_history_is_deterministic():
    a = MockMarketBackend().get_history("NVDA", 60)
    b = MockMarketBackend().get_history("NVDA", 60)
    assert len(a) == 60
    assert [x.close for x in a] == [x.close for x in b]
    # Different symbols → different series.
    c = MockMarketBackend().get_history("AAPL", 60)
    assert [x.close for x in a] != [x.close for x in c]


def test_mock_snapshot_and_fundamentals():
    be = MockMarketBackend()
    snap = be.get_snapshot("MSFT")
    assert snap.price > 0
    assert snap.week52_high >= snap.week52_low
    f = be.get_fundamentals("MSFT")
    assert f.pe is not None and f.pe > 0


def test_factory_returns_mock_by_default():
    assert get_market_backend().name == "mock"


def test_build_market_context_scores_in_range():
    ctx = build_market_context("NVDA", Stance.BULLISH)
    assert ctx is not None
    assert 0 <= ctx.technical_score <= 100
    assert 0 <= ctx.fundamental_score <= 100
    assert ctx.levels.is_valid
    assert ctx.snapshot.sector


def test_bearish_context_inverts_levels():
    ctx = build_market_context("AAPL", Stance.BEARISH)
    assert ctx is not None
    # Short setup: stop above entry, target below.
    assert ctx.levels.stop_loss > ctx.levels.entry
    assert ctx.levels.target_price < ctx.levels.entry
