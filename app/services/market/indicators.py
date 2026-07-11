"""Technical indicators in pure numpy (no TA-Lib / pandas-ta dependency).

Each function takes plain arrays and returns numpy arrays (or a final scalar via
``compute_technicals``). Implementations follow the standard/Wilder definitions
so results line up with common charting tools.
"""

from __future__ import annotations

import numpy as np

from app.services.market.schemas import OHLCVBar, Technicals


def sma(values: np.ndarray, window: int) -> np.ndarray:
    """Simple moving average (NaN until the window fills)."""
    if len(values) < window:
        return np.full(len(values), np.nan)
    out = np.full(len(values), np.nan)
    cumsum = np.cumsum(np.insert(values, 0, 0.0))
    out[window - 1 :] = (cumsum[window:] - cumsum[:-window]) / window
    return out


def ema(values: np.ndarray, span: int) -> np.ndarray:
    """Exponential moving average (seeded with the first value)."""
    if len(values) == 0:
        return values
    alpha = 2.0 / (span + 1.0)
    out = np.empty(len(values))
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = alpha * values[i] + (1 - alpha) * out[i - 1]
    return out


def _wilder(values: np.ndarray, period: int) -> np.ndarray:
    """Wilder's smoothing (used by RSI, ATR, ADX)."""
    out = np.full(len(values), np.nan)
    if len(values) < period:
        return out
    out[period - 1] = values[:period].mean()
    for i in range(period, len(values)):
        out[i] = (out[i - 1] * (period - 1) + values[i]) / period
    return out


def rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    if len(close) < period + 1:
        return np.full(len(close), np.nan)
    delta = np.diff(close, prepend=close[0])
    gain = np.clip(delta, 0, None)
    loss = -np.clip(delta, None, 0)
    avg_gain = _wilder(gain, period)
    avg_loss = _wilder(loss, period)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = np.where(avg_loss == 0, np.inf, avg_gain / avg_loss)
    return 100.0 - 100.0 / (1.0 + rs)


def macd(
    close: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = ema(macd_line, signal)
    return macd_line, signal_line, macd_line - signal_line


def true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    return np.maximum.reduce([high - low, np.abs(high - prev_close), np.abs(low - prev_close)])


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    return _wilder(true_range(high, low, close), period)


def adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    if len(close) < 2 * period:
        return np.full(len(close), np.nan)
    up_move = np.diff(high, prepend=high[0])
    down_move = -np.diff(low, prepend=low[0])
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr = _wilder(true_range(high, low, close), period)
    plus_di = 100.0 * _wilder(plus_dm, period) / tr
    minus_di = 100.0 * _wilder(minus_dm, period) / tr
    denom = plus_di + minus_di
    dx = 100.0 * np.abs(plus_di - minus_di) / np.where(denom == 0, np.nan, denom)
    return _wilder(np.nan_to_num(dx), period)


def bollinger(
    close: np.ndarray, window: int = 20, k: float = 2.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mid = sma(close, window)
    std = np.full(len(close), np.nan)
    for i in range(window - 1, len(close)):
        std[i] = close[i - window + 1 : i + 1].std()
    return mid + k * std, mid, mid - k * std


def vwap(high: np.ndarray, low: np.ndarray, close: np.ndarray, volume: np.ndarray) -> float:
    typical = (high + low + close) / 3.0
    vol_sum = volume.sum()
    return float((typical * volume).sum() / vol_sum) if vol_sum > 0 else float(close[-1])


def annualized_volatility(close: np.ndarray) -> float:
    if len(close) < 2:
        return 0.0
    rets = np.diff(close) / close[:-1]
    return float(np.std(rets) * np.sqrt(252))


def _last(arr: np.ndarray, default: float = 0.0) -> float:
    if len(arr) == 0:
        return default
    v = arr[-1]
    return float(v) if np.isfinite(v) else default


def compute_technicals(bars: list[OHLCVBar]) -> Technicals:
    """Reduce OHLCV history to the latest value of each indicator."""
    if not bars:
        return Technicals()

    close = np.array([b.close for b in bars], dtype=float)
    high = np.array([b.high for b in bars], dtype=float)
    low = np.array([b.low for b in bars], dtype=float)
    volume = np.array([b.volume for b in bars], dtype=float)

    macd_line, signal_line, hist = macd(close)
    bb_up, _bb_mid, bb_lo = bollinger(close)

    hi_52 = float(high[-252:].max()) if len(high) else 0.0
    lo_52 = float(low[-252:].min()) if len(low) else 0.0
    span = hi_52 - lo_52
    pos = float((close[-1] - lo_52) / span) if span > 0 else 0.5

    def _ret(n: int) -> float:
        if len(close) <= n or close[-n - 1] == 0:
            return 0.0
        return float(close[-1] / close[-n - 1] - 1.0)

    return Technicals(
        price=float(close[-1]),
        sma_50=_last(sma(close, 50), float(close[-1])),
        sma_200=_last(sma(close, 200), float(close[-1])),
        ema_20=_last(ema(close, 20), float(close[-1])),
        rsi_14=_last(rsi(close, 14), 50.0),
        macd=_last(macd_line),
        macd_signal=_last(signal_line),
        macd_hist=_last(hist),
        adx_14=_last(adx(high, low, close, 14)),
        atr_14=_last(atr(high, low, close, 14)),
        bb_upper=_last(bb_up, float(close[-1])),
        bb_lower=_last(bb_lo, float(close[-1])),
        vwap=vwap(high, low, close, volume),
        ret_20d=_ret(20),
        ret_60d=_ret(60),
        week52_position=max(0.0, min(1.0, pos)),
    )
