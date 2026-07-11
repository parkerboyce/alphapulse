"""Paper-trading endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy import asc, desc, select
from sqlalchemy.orm import Session

from app.api.schemas import (
    PaperEquityOut,
    PaperPositionOut,
    PaperStateOut,
    PaperTradeOut,
)
from app.database import get_session
from app.models import PaperAccount, PaperEquityPoint, PaperPosition, PaperTrade
from app.services.market import get_market_backend
from app.services.portfolio import get_or_create_account, mark_to_market, rebalance

router = APIRouter(prefix="/paper", tags=["paper"])


def _state(session: Session, account: PaperAccount) -> PaperStateOut:
    backend = get_market_backend()
    positions = session.scalars(
        select(PaperPosition).where(PaperPosition.account_id == account.id)
    ).all()
    pos_out: list[PaperPositionOut] = []
    pos_value = 0.0
    for p in positions:
        price = float(backend.get_snapshot(p.symbol).price or p.avg_price)
        mv = p.shares * price
        pos_value += mv
        pos_out.append(
            PaperPositionOut(
                symbol=p.symbol,
                shares=round(p.shares, 4),
                avg_price=round(p.avg_price, 2),
                price=round(price, 2),
                market_value=round(mv, 2),
                unrealized_pnl=round((price - p.avg_price) * p.shares, 2),
            )
        )
    equity = account.cash + pos_value
    trades = session.scalars(
        select(PaperTrade)
        .where(PaperTrade.account_id == account.id)
        .order_by(desc(PaperTrade.id))
        .limit(50)
    ).all()
    curve = session.scalars(
        select(PaperEquityPoint)
        .where(PaperEquityPoint.account_id == account.id)
        .order_by(asc(PaperEquityPoint.id))
    ).all()
    return PaperStateOut(
        name=account.name,
        starting_cash=account.starting_cash,
        cash=round(account.cash, 2),
        equity=round(equity, 2),
        total_return=round(equity / account.starting_cash - 1.0, 4),
        positions=pos_out,
        recent_trades=[
            PaperTradeOut(
                symbol=t.symbol,
                side=t.side,
                shares=t.shares,
                price=t.price,
                value=t.value,
                realized_pnl=t.realized_pnl,
                at=t.created_at,
            )
            for t in trades
        ],
        equity_curve=[
            PaperEquityOut(
                equity=e.equity, cash=e.cash, positions_value=e.positions_value, at=e.created_at
            )
            for e in curve
        ],
    )


@router.get("", response_model=PaperStateOut)
def state(session: Session = Depends(get_session)) -> PaperStateOut:
    account = get_or_create_account(session)
    session.commit()
    return _state(session, account)


@router.post("/rebalance", response_model=PaperStateOut)
def do_rebalance(
    top_n: int | None = Query(None, ge=1, le=50),
    run_id: int | None = Query(None),
    session: Session = Depends(get_session),
) -> PaperStateOut:
    account = get_or_create_account(session)
    rebalance(session, account, top_n=top_n, run_id=run_id)
    session.commit()
    return _state(session, account)


@router.post("/mark", response_model=PaperStateOut)
def do_mark(session: Session = Depends(get_session)) -> PaperStateOut:
    account = get_or_create_account(session)
    mark_to_market(session, account)
    session.commit()
    return _state(session, account)
