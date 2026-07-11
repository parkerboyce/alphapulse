"""Backtesting service: vectorized top-N portfolio simulation + metrics."""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.models import BacktestRun
from app.services.backtesting.engine import run_backtest
from app.services.backtesting.schemas import (
    BacktestConfig,
    BacktestResult,
    EquityPoint,
    Trade,
)

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "EquityPoint",
    "Trade",
    "persist_backtest",
    "run_backtest",
]


def persist_backtest(session: Session, result: BacktestResult) -> BacktestRun:
    """Store a backtest result and return the ORM row."""
    row = BacktestRun(
        signal=result.config.signal,
        direction=result.config.direction,
        top_n=result.config.top_n,
        sharpe=result.metrics.get("sharpe", 0.0),
        n_trades=result.n_trades,
        config=result.config.model_dump(),
        metrics=result.metrics,
        equity_curve=[p.model_dump() for p in result.equity_curve],
    )
    session.add(row)
    session.flush()
    return row
