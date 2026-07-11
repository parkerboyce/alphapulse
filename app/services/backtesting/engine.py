"""Vectorized top-N portfolio backtester (numpy/pandas — no vectorbt dependency).

At each rebalance date it ranks the universe by a signal (momentum, or the
Phase-5 ML forecast), forms an equal- or risk-weighted top-N portfolio
(long-only or long/short), holds for ``holding_days``, and compounds the actual
forward price moves into an equity curve. Benchmarked against SPY.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.core import get_logger
from app.ml.features import build_price_features
from app.ml.trainer import DEFAULT_UNIVERSE
from app.services.backtesting.metrics import performance_metrics
from app.services.backtesting.schemas import (
    BacktestConfig,
    BacktestResult,
    EquityPoint,
    Trade,
)
from app.services.market import get_market_backend

log = get_logger(__name__)


def _load_closes(symbols: list[str], history_days: int) -> tuple[pd.DataFrame, dict]:
    backend = get_market_backend()
    closes: dict[str, list[float]] = {}
    bars_by_symbol: dict[str, list] = {}
    for sym in symbols:
        bars = backend.get_history(sym, history_days)
        bars_by_symbol[sym] = bars
        closes[sym] = [b.close for b in bars]
    return pd.DataFrame(closes), bars_by_symbol


def _signal_series(
    config: BacktestConfig,
    closes: pd.DataFrame,
    t: int,
    feature_panels: dict[str, pd.DataFrame] | None,
    ml_models: dict,
) -> pd.Series:
    if config.signal == "ml" and feature_panels and ml_models:
        horizon = min(ml_models, key=lambda h: abs(h - config.holding_days))
        model = ml_models[horizon]
        vals: dict[str, float] = {}
        for sym, feats in feature_panels.items():
            row = feats.iloc[t]
            if row.isnull().any():
                continue
            vals[sym] = float(model.predict(row.to_numpy(dtype=float).reshape(1, -1))[0])
        return pd.Series(vals)
    # momentum: trailing return over the lookback window
    if t - config.lookback < 0:
        return pd.Series(dtype=float)
    return closes.iloc[t] / closes.iloc[t - config.lookback] - 1.0


def _build_weights(
    signal: pd.Series, config: BacktestConfig, daily_ret: pd.DataFrame, t: int
) -> pd.Series:
    weights = pd.Series(0.0, index=daily_ret.columns)
    valid = signal.dropna()
    if valid.empty:
        return weights
    ranked = valid.sort_values(ascending=False)
    longs = list(ranked.index[: config.top_n])
    shorts = list(ranked.index[-config.top_n :]) if config.direction == "long_short" else []
    shorts = [s for s in shorts if s not in longs]

    def _sleeve(members: list[str], gross: float, sign: float) -> None:
        if not members:
            return
        if config.sizing == "risk_adjusted":
            window = daily_ret[members].iloc[max(0, t - config.lookback) : t]
            inv_vol = 1.0 / (window.std() + 1e-6)
            w = inv_vol / inv_vol.sum() * gross
        else:
            w = pd.Series(gross / len(members), index=members)
        for sym in members:
            weights[sym] = sign * float(w[sym])

    if config.direction == "long_short":
        _sleeve(longs, 0.5, 1.0)
        _sleeve(shorts, 0.5, -1.0)
    else:
        _sleeve(longs, 1.0, 1.0)
    return weights


def run_backtest(config: BacktestConfig, session: Session | None = None) -> BacktestResult:
    """Run a backtest and return metrics, an equity curve, and the trade log."""
    universe = config.universe or DEFAULT_UNIVERSE
    symbols = sorted(set(universe) | {config.benchmark})
    closes, bars_by_symbol = _load_closes(symbols, config.history_days)
    daily_ret = closes.pct_change().fillna(0.0)
    t_len = len(closes)

    bench = config.benchmark
    bench_daily = daily_ret[bench].to_numpy()

    feature_panels: dict[str, pd.DataFrame] | None = None
    ml_models: dict = {}
    warmup = max(config.lookback, 60)
    if config.signal == "ml":
        from app.ml.predictor import load_models

        ml_models = load_models(session) if session is not None else {}
        if ml_models:
            feature_panels = {s: build_price_features(bars_by_symbol[s]) for s in universe}
            warmup = max(warmup, 210)
        else:
            log.warning("backtest.ml_unavailable_fallback_momentum")

    trade_universe = [s for s in universe if s != bench] if len(universe) > 1 else universe
    port_daily = np.zeros(t_len)
    trades: list[Trade] = []
    gross_exposure: list[float] = []
    turnover: list[float] = []
    prev_weights = pd.Series(0.0, index=daily_ret.columns)

    rebal_days = list(range(warmup, t_len - 1, config.holding_days))
    for k, t in enumerate(rebal_days):
        end = rebal_days[k + 1] if k + 1 < len(rebal_days) else t_len - 1
        sig = _signal_series(config, closes, t, feature_panels, ml_models)
        sig = sig[[s for s in sig.index if s in trade_universe]] if not sig.empty else sig
        weights = _build_weights(sig, config, daily_ret, t)

        window = daily_ret.iloc[t + 1 : end + 1]
        port_daily[t + 1 : end + 1] = window.to_numpy() @ weights.to_numpy()

        for sym, w in weights.items():
            if w == 0:
                continue
            price_ret = closes[sym].iloc[end] / closes[sym].iloc[t] - 1.0
            trades.append(
                Trade(
                    symbol=sym,
                    side="long" if w > 0 else "short",
                    entry_day=t,
                    exit_day=end,
                    weight=round(float(w), 4),
                    ret=round(float(w * price_ret), 5),
                )
            )
        gross_exposure.append(float(weights.abs().sum()))
        turnover.append(float((weights - prev_weights).abs().sum()))
        prev_weights = weights

    if not rebal_days:
        raise ValueError("Not enough history for a backtest.")

    start, stop = rebal_days[0] + 1, rebal_days[-1]
    active = port_daily[start : stop + 1]
    bench_active = bench_daily[start : stop + 1]

    metrics = performance_metrics(
        active, bench_active, [t.ret for t in trades], gross_exposure, turnover
    )

    equity = np.cumprod(1.0 + active)
    bench_equity = np.cumprod(1.0 + bench_active)
    curve = [
        EquityPoint(day=start + i, equity=round(float(e), 5), benchmark=round(float(b), 5))
        for i, (e, b) in enumerate(zip(equity, bench_equity, strict=True))
    ]

    log.info(
        "backtest.done",
        signal=config.signal,
        top_n=config.top_n,
        direction=config.direction,
        sharpe=metrics.get("sharpe"),
        trades=len(trades),
    )
    return BacktestResult(
        config=config, metrics=metrics, equity_curve=curve, trades=trades, n_trades=len(trades)
    )
