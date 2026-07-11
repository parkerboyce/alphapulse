"""Technical- and fundamental-analysis scoring + trade levels.

All explainable and deterministic. The technical score measures whether the
chart *confirms the Reddit-derived directional stance* (so it's stance-aware);
the fundamental score is a stance-independent quality/value blend.
"""

from __future__ import annotations

from app.config import settings
from app.models.enums import Stance
from app.services.market.schemas import Fundamentals, Technicals, TradeLevels


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _norm_higher(v: float, lo: float, hi: float) -> float:
    return _clamp01((v - lo) / (hi - lo)) if hi > lo else 0.5


def _norm_lower(v: float, lo: float, hi: float) -> float:
    return 1.0 - _norm_higher(v, lo, hi)


def technical_score(t: Technicals, stance: Stance) -> tuple[float, dict[str, float]]:
    """0-100 rating of how strongly the technicals confirm ``stance``."""
    votes = {
        "price_above_sma50": 1.0 if t.price > t.sma_50 else -1.0,
        "sma50_above_sma200": 1.0 if t.sma_50 > t.sma_200 else -1.0,
        "macd_positive": 1.0 if t.macd_hist > 0 else -1.0,
        "rsi_above_50": 1.0 if t.rsi_14 > 50 else -1.0,
        "momentum_20d": 1.0 if t.ret_20d > 0 else -1.0,
    }
    trend = sum(votes.values()) / len(votes)  # -1..1 (bullish-oriented)

    if stance == Stance.BEARISH:
        trend = -trend
    elif stance == Stance.NEUTRAL:
        trend = abs(trend) * 0.5

    # ADX scales how meaningful the trend is (weak trend → pull toward neutral).
    adx_w = min(1.0, t.adx_14 / 40.0) if t.adx_14 > 0 else 0.5
    confirm = trend * (0.5 + 0.5 * adx_w)
    score = round(max(0.0, min(100.0, 50.0 + 50.0 * confirm)), 1)

    breakdown = {k: round(v, 1) for k, v in votes.items()}
    breakdown["trend"] = round(trend, 3)
    breakdown["adx_weight"] = round(adx_w, 3)
    return score, breakdown


def fundamental_score(f: Fundamentals) -> tuple[float, dict[str, float]]:
    """0-100 quality/value blend over whichever metrics are present."""
    growth = _avg_present(
        [
            _maybe(f.revenue_growth, lambda v: _norm_higher(v, -0.1, 0.40)),
            _maybe(f.eps_growth, lambda v: _norm_higher(v, -0.1, 0.50)),
        ]
    )
    profitability = _avg_present(
        [
            _maybe(f.gross_margin, lambda v: _norm_higher(v, 0.0, 0.70)),
            _maybe(f.operating_margin, lambda v: _norm_higher(v, -0.05, 0.30)),
            _maybe(f.roe, lambda v: _norm_higher(v, 0.0, 0.40)),
            _maybe(f.roic, lambda v: _norm_higher(v, 0.0, 0.30)),
        ]
    )
    value = _avg_present(
        [
            _maybe(f.pe, lambda v: _norm_lower(v, 5, 60)),
            _maybe(f.ps, lambda v: _norm_lower(v, 1, 25)),
            _maybe(f.ev_ebitda, lambda v: _norm_lower(v, 5, 40)),
        ]
    )
    health = None
    if f.total_cash is not None and f.total_debt is not None:
        ratio = f.total_cash / (f.total_debt + 1.0)
        health = _clamp01(ratio / 2.0)  # cash >= 2x debt -> full marks

    parts = {"growth": growth, "profitability": profitability, "value": value, "health": health}
    present = {k: v for k, v in parts.items() if v is not None}
    if not present:
        return 0.0, {}

    # Quality-tilted blend.
    weights = {"growth": 0.30, "profitability": 0.35, "value": 0.25, "health": 0.10}
    wsum = sum(weights[k] for k in present)
    score = sum(present[k] * weights[k] for k in present) / wsum * 100.0

    breakdown = {k: round(v * 100, 1) for k, v in present.items()}
    return round(score, 1), breakdown


def trade_levels(price: float, atr: float, stance: Stance) -> TradeLevels:
    """Direction-aware entry/stop/target from price + ATR."""
    if price <= 0:
        return TradeLevels()
    if atr <= 0:
        atr = price * 0.03  # fallback 3% band
    k, m = settings.atr_stop_multiplier, settings.atr_target_multiplier

    if stance == Stance.BEARISH:
        stop = price + k * atr
        target = max(0.01, price - m * atr)
    else:  # bullish / neutral → long bias
        stop = max(0.01, price - k * atr)
        target = price + m * atr

    return TradeLevels(
        entry=round(price, 2),
        stop_loss=round(stop, 2),
        target_price=round(target, 2),
        rr_ratio=round(m / k, 2) if k > 0 else 0.0,
    )


def _maybe(value: float | None, fn) -> float | None:
    return None if value is None else fn(value)


def _avg_present(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None
