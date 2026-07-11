"""Performance metrics from a daily-return series.

Pure numpy — Sharpe, Sortino, max drawdown, CAGR, win rate, profit factor,
exposure, turnover, alpha/beta vs a benchmark.
"""

from __future__ import annotations

import numpy as np

_ANN = 252.0


def performance_metrics(
    daily: np.ndarray,
    benchmark_daily: np.ndarray,
    trade_returns: list[float],
    gross_exposure: list[float],
    turnover: list[float],
) -> dict[str, float]:
    """Compute a standard performance summary. ``daily`` = portfolio daily returns."""
    daily = np.asarray(daily, dtype=float)
    n = len(daily)
    if n == 0:
        return {}

    total_return = float(np.prod(1.0 + daily) - 1.0)
    cagr = float((1.0 + total_return) ** (_ANN / n) - 1.0) if total_return > -1 else -1.0
    ann_return = float(np.mean(daily) * _ANN)
    ann_vol = float(np.std(daily) * np.sqrt(_ANN))
    sharpe = ann_return / ann_vol if ann_vol > 0 else 0.0

    downside = daily[daily < 0]
    dd_std = float(np.std(downside) * np.sqrt(_ANN)) if downside.size else 0.0
    sortino = ann_return / dd_std if dd_std > 0 else 0.0

    equity = np.cumprod(1.0 + daily)
    peak = np.maximum.accumulate(equity)
    max_drawdown = float(np.min(equity / peak - 1.0))

    wins = [r for r in trade_returns if r > 0]
    losses = [r for r in trade_returns if r < 0]
    win_rate = len(wins) / len(trade_returns) if trade_returns else 0.0
    gross_loss = abs(sum(losses))
    profit_factor = min(99.0, sum(wins) / gross_loss) if gross_loss > 0 else float(len(wins) > 0)

    exposure = float(np.mean(gross_exposure)) if gross_exposure else 0.0
    turnover_avg = float(np.mean(turnover)) if turnover else 0.0

    beta, alpha = 0.0, ann_return
    b = np.asarray(benchmark_daily, dtype=float)
    if len(b) == n and np.var(b) > 0:
        beta = float(np.cov(daily, b)[0, 1] / np.var(b))
        alpha = float(ann_return - beta * (np.mean(b) * _ANN))

    return {
        "total_return": round(total_return, 4),
        "cagr": round(cagr, 4),
        "ann_return": round(ann_return, 4),
        "ann_volatility": round(ann_vol, 4),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "max_drawdown": round(max_drawdown, 4),
        "win_rate": round(win_rate, 4),
        "profit_factor": round(profit_factor, 3),
        "exposure": round(exposure, 3),
        "turnover": round(turnover_avg, 3),
        "alpha": round(alpha, 4),
        "beta": round(beta, 3),
    }
