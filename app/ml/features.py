"""Feature engineering for return prediction.

Builds market-derived features from OHLCV history — available *both* historically
(for training labels) and live (for prediction), which avoids train/serve skew.
Alt-data features (mention velocity, sentiment) feed the opportunity *score*
directly today; wiring them into the ML labels needs a historical alt-data store
(the `TickerStat` time series now accumulates it) and is a later step.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.services.market.indicators import atr, macd, rsi, sma
from app.services.market.schemas import OHLCVBar

# The model's feature columns, in a fixed order.
FEATURE_COLUMNS: list[str] = [
    "ret_1d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "rsi_14",
    "macd_hist_pct",
    "sma50_ratio",
    "sma200_ratio",
    "vol_20",
    "volume_z",
    "atr_pct",
]


def build_price_features(bars: list[OHLCVBar]) -> pd.DataFrame:
    """Per-day market features (NaN where an indicator is undefined)."""
    if len(bars) < 30:
        return pd.DataFrame(columns=FEATURE_COLUMNS)

    close = np.array([b.close for b in bars], dtype=float)
    high = np.array([b.high for b in bars], dtype=float)
    low = np.array([b.low for b in bars], dtype=float)
    volume = np.array([b.volume for b in bars], dtype=float)
    s = pd.Series(close)

    def _trailing_ret(n: int) -> pd.Series:
        return s / s.shift(n) - 1.0

    _macd_line, _sig, hist = macd(close)
    sma50 = sma(close, 50)
    sma200 = sma(close, 200)

    df = pd.DataFrame(
        {
            "ret_1d": _trailing_ret(1),
            "ret_5d": _trailing_ret(5),
            "ret_10d": _trailing_ret(10),
            "ret_20d": _trailing_ret(20),
            "rsi_14": pd.Series(rsi(close, 14)),
            "macd_hist_pct": pd.Series(hist) / s,
            "sma50_ratio": s / pd.Series(sma50) - 1.0,
            "sma200_ratio": s / pd.Series(sma200) - 1.0,
            "vol_20": pd.Series(close).pct_change().rolling(20).std(),
            "volume_z": (pd.Series(volume) - pd.Series(volume).rolling(20).mean())
            / (pd.Series(volume).rolling(20).std() + 1e-9),
            "atr_pct": pd.Series(atr(high, low, close, 14)) / s,
        }
    )
    return df[FEATURE_COLUMNS]


def build_training_frame(bars: list[OHLCVBar], horizons: list[int]) -> pd.DataFrame:
    """Features + forward-return labels (``fwd_{h}``) per day, NaN rows dropped."""
    feats = build_price_features(bars)
    if feats.empty:
        return feats

    close = pd.Series([b.close for b in bars], dtype=float)
    out = feats.copy()
    for h in horizons:
        out[f"fwd_{h}"] = close.shift(-h) / close - 1.0
    return out.dropna().reset_index(drop=True)


def latest_feature_row(bars: list[OHLCVBar]) -> np.ndarray | None:
    """The most recent fully-defined feature vector, shape (n_features,)."""
    feats = build_price_features(bars).dropna()
    if feats.empty:
        return None
    return feats.iloc[-1].to_numpy(dtype=float)
