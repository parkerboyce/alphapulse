"""ML feature engineering."""

from __future__ import annotations

from datetime import date, timedelta

from app.ml.features import (
    FEATURE_COLUMNS,
    build_price_features,
    build_training_frame,
    latest_feature_row,
)
from app.services.market import MockMarketBackend
from app.services.market.schemas import OHLCVBar


def _rising_bars(n: int = 300) -> list[OHLCVBar]:
    today = date.today()
    bars = []
    for i in range(n):
        close = 100.0 + i  # strictly increasing
        bars.append(
            OHLCVBar(
                day=today - timedelta(days=n - 1 - i),
                open=close - 0.5,
                high=close + 1,
                low=close - 1,
                close=close,
                volume=1_000_000 + i,
            )
        )
    return bars


def test_price_features_columns_and_length():
    bars = MockMarketBackend().get_history("NVDA", 250)
    feats = build_price_features(bars)
    assert list(feats.columns) == FEATURE_COLUMNS
    assert len(feats) == len(bars)


def test_training_frame_has_labels_and_no_nan():
    bars = MockMarketBackend().get_history("AAPL", 300)
    frame = build_training_frame(bars, [5, 20])
    assert "fwd_5" in frame.columns and "fwd_20" in frame.columns
    assert not frame.isnull().any().any()
    assert len(frame) > 0


def test_forward_returns_positive_on_rising_series():
    frame = build_training_frame(_rising_bars(300), [5, 20])
    # A monotonically rising price → every forward return is positive.
    assert (frame["fwd_5"] > 0).all()
    assert (frame["fwd_20"] > 0).all()


def test_latest_feature_row_shape():
    bars = MockMarketBackend().get_history("MSFT", 250)
    row = latest_feature_row(bars)
    assert row is not None
    assert row.shape == (len(FEATURE_COLUMNS),)


def test_insufficient_history_returns_empty():
    assert build_price_features([]).empty
    assert latest_feature_row([]) is None
