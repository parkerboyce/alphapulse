"""Technical / fundamental scoring + trade levels."""

from __future__ import annotations

from app.models.enums import Stance
from app.services.market.schemas import Fundamentals, Technicals
from app.services.scoring import fundamental_score, technical_score, trade_levels


def _uptrend() -> Technicals:
    return Technicals(
        price=110,
        sma_50=100,
        sma_200=90,
        ema_20=108,
        rsi_14=62,
        macd_hist=1.5,
        adx_14=32,
        atr_14=3.0,
        ret_20d=0.08,
        week52_position=0.85,
    )


def test_technical_confirms_bullish_but_not_bearish():
    up = _uptrend()
    bull, _ = technical_score(up, Stance.BULLISH)
    bear, _ = technical_score(up, Stance.BEARISH)
    assert bull > 70
    assert bear < 30
    assert bull + bear == 100.0 or abs((bull + bear) - 100.0) < 5  # roughly mirror


def test_fundamental_score_prefers_quality():
    strong = Fundamentals(
        revenue_growth=0.35,
        eps_growth=0.40,
        gross_margin=0.70,
        operating_margin=0.30,
        roe=0.35,
        roic=0.25,
        pe=15,
        ps=4,
        ev_ebitda=10,
        total_cash=5e10,
        total_debt=1e9,
    )
    weak = Fundamentals(
        revenue_growth=-0.10,
        eps_growth=-0.20,
        gross_margin=0.15,
        operating_margin=-0.05,
        roe=-0.05,
        roic=-0.02,
        pe=85,
        ps=28,
        ev_ebitda=42,
        total_cash=1e8,
        total_debt=4e10,
    )
    s_strong, _ = fundamental_score(strong)
    s_weak, _ = fundamental_score(weak)
    assert s_strong > s_weak
    assert 0 <= s_weak <= 100 and 0 <= s_strong <= 100


def test_fundamental_score_handles_missing():
    score, breakdown = fundamental_score(Fundamentals())  # all None
    assert score == 0.0
    assert breakdown == {}


def test_trade_levels_direction_aware():
    long_lv = trade_levels(100, 2.0, Stance.BULLISH)
    assert long_lv.stop_loss < long_lv.entry < long_lv.target_price

    short_lv = trade_levels(100, 2.0, Stance.BEARISH)
    assert short_lv.stop_loss > short_lv.entry > short_lv.target_price
    assert short_lv.rr_ratio > 0
