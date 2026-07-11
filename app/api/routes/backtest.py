"""Backtesting endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.api.schemas import BacktestSummaryOut
from app.database import get_session
from app.models import BacktestRun
from app.services.backtesting import BacktestConfig, BacktestResult, persist_backtest, run_backtest
from app.services.backtesting.schemas import Direction, Signal, Sizing

router = APIRouter(prefix="/backtest", tags=["backtest"])


@router.post("", response_model=BacktestResult)
def run(
    top_n: int = Query(10, ge=1, le=50),
    direction: Direction = Query("long_only"),
    sizing: Sizing = Query("equal"),
    signal: Signal = Query("momentum"),
    holding_days: int = Query(10, ge=1, le=120),
    lookback: int = Query(20, ge=2, le=200),
    session: Session = Depends(get_session),
) -> BacktestResult:
    config = BacktestConfig(
        top_n=top_n,
        direction=direction,
        sizing=sizing,
        signal=signal,
        holding_days=holding_days,
        lookback=lookback,
    )
    result = run_backtest(config, session=session)
    persist_backtest(session, result)
    session.commit()
    return result


@router.get("", response_model=list[BacktestSummaryOut])
def history(
    limit: int = Query(20, ge=1, le=100),
    session: Session = Depends(get_session),
) -> list[BacktestSummaryOut]:
    rows = session.scalars(select(BacktestRun).order_by(desc(BacktestRun.id)).limit(limit)).all()
    return [
        BacktestSummaryOut(
            id=r.id,
            signal=r.signal,
            direction=r.direction,
            top_n=r.top_n,
            sharpe=r.sharpe,
            n_trades=r.n_trades,
            metrics=r.metrics or {},
            created_at=r.created_at,
        )
        for r in rows
    ]


@router.get("/{run_id}")
def detail(run_id: int, session: Session = Depends(get_session)) -> dict:
    row = session.get(BacktestRun, run_id)
    if row is None:
        raise HTTPException(status_code=404, detail="backtest not found")
    return {
        "id": row.id,
        "config": row.config,
        "metrics": row.metrics,
        "equity_curve": row.equity_curve,
        "n_trades": row.n_trades,
    }
