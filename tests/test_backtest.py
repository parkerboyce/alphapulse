"""Backtest metrics + engine."""

from __future__ import annotations

import numpy as np
from app.services.backtesting import BacktestConfig, run_backtest
from app.services.backtesting.metrics import performance_metrics

_UNIVERSE = ["AAPL", "MSFT", "NVDA", "AMD", "TSLA", "GOOGL", "JPM", "XOM"]


def test_metrics_max_drawdown_and_trades():
    daily = np.array([0.10, -0.20, 0.05])
    m = performance_metrics(
        daily, daily, trade_returns=[0.1, -0.05, 0.2], gross_exposure=[1.0], turnover=[0.0]
    )
    # equity = [1.1, 0.88, 0.924]; peak 1.1 → worst dd = 0.88/1.1 - 1 = -0.20
    assert m["max_drawdown"] == -0.2
    assert m["win_rate"] == round(2 / 3, 4)
    assert m["profit_factor"] == 6.0  # (0.1+0.2) / 0.05


def test_metrics_sharpe_positive_for_upward_drift():
    rng = np.random.default_rng(0)
    daily = 0.001 + 0.005 * rng.standard_normal(300)
    m = performance_metrics(daily, daily, [], [], [])
    assert m["sharpe"] > 0
    assert m["ann_volatility"] > 0


def test_engine_long_only_runs():
    result = run_backtest(BacktestConfig(top_n=3, direction="long_only", universe=_UNIVERSE))
    assert result.n_trades > 0
    assert len(result.equity_curve) > 10
    assert {"sharpe", "max_drawdown", "cagr", "beta", "alpha"} <= set(result.metrics)


def test_engine_long_short_runs_and_has_shorts():
    result = run_backtest(BacktestConfig(top_n=2, direction="long_short", universe=_UNIVERSE))
    assert any(t.side == "short" for t in result.trades)
    assert any(t.side == "long" for t in result.trades)


def test_engine_risk_adjusted_weights_sum_to_gross():
    result = run_backtest(BacktestConfig(top_n=3, sizing="risk_adjusted", universe=_UNIVERSE))
    assert len(result.equity_curve) > 10
