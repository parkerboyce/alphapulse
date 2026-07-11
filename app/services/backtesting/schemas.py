"""Backtesting DTOs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Direction = Literal["long_only", "long_short"]
Sizing = Literal["equal", "risk_adjusted"]
Signal = Literal["momentum", "ml"]


class BacktestConfig(BaseModel):
    top_n: int = 10
    direction: Direction = "long_only"
    sizing: Sizing = "equal"
    signal: Signal = "momentum"
    holding_days: int = 10
    lookback: int = 20
    history_days: int = 500
    benchmark: str = "SPY"
    universe: list[str] = Field(default_factory=list)  # empty → DEFAULT_UNIVERSE


class Trade(BaseModel):
    symbol: str
    side: str  # long | short
    entry_day: int
    exit_day: int
    weight: float
    ret: float  # weighted contribution to portfolio return


class EquityPoint(BaseModel):
    day: int
    equity: float
    benchmark: float


class BacktestResult(BaseModel):
    config: BacktestConfig
    metrics: dict[str, float]
    equity_curve: list[EquityPoint]
    trades: list[Trade]
    n_trades: int
