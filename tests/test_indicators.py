"""Technical indicator math."""

from __future__ import annotations

import numpy as np
from app.services.market import compute_technicals
from app.services.market.indicators import atr, ema, macd, rsi, sma
from app.services.market.mock_backend import MockMarketBackend


def test_sma_known_values():
    v = np.array([1, 2, 3, 4, 5], dtype=float)
    out = sma(v, 3)
    assert np.isnan(out[0]) and np.isnan(out[1])
    assert out[2] == 2.0  # mean(1,2,3)
    assert out[-1] == 4.0  # mean(3,4,5)


def test_ema_known_values():
    v = np.array([1, 2, 3, 4, 5], dtype=float)
    out = ema(v, 3)  # alpha = 0.5
    assert out[0] == 1.0
    assert abs(out[-1] - 4.0625) < 1e-6


def test_rsi_all_gains_saturates_high():
    v = np.arange(1, 40, dtype=float)  # strictly increasing
    r = rsi(v, 14)
    assert r[-1] > 99.0


def test_rsi_all_losses_saturates_low():
    v = np.arange(40, 1, -1, dtype=float)  # strictly decreasing
    r = rsi(v, 14)
    assert r[-1] < 1.0


def test_atr_positive():
    n = 40
    high = np.linspace(10, 20, n) + 1
    low = np.linspace(10, 20, n) - 1
    close = np.linspace(10, 20, n)
    a = atr(high, low, close, 14)
    assert a[-1] > 0


def test_macd_shapes():
    v = np.random.default_rng(0).normal(100, 5, 100).cumsum()
    line, signal, hist = macd(v)
    assert len(line) == len(signal) == len(hist) == 100


def test_compute_technicals_from_mock_bars():
    bars = MockMarketBackend().get_history("NVDA", 200)
    t = compute_technicals(bars)
    assert t.price > 0
    assert 0 <= t.rsi_14 <= 100
    assert 0.0 <= t.week52_position <= 1.0
    assert t.atr_14 >= 0
