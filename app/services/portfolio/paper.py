"""Paper-trading engine.

A simple long-only paper account that rebalances into the current top bullish
opportunities, marks to market against (mock or live) prices, and records
positions, trades, and an equity curve. **Never** touches a real broker — that's
Phase 7, behind explicit confirmation.
"""

from __future__ import annotations

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.config import settings
from app.core import get_logger
from app.models import (
    PaperAccount,
    PaperEquityPoint,
    PaperPosition,
    PaperTrade,
)
from app.services import queries
from app.services.market import get_market_backend

log = get_logger(__name__)


def get_or_create_account(session: Session, name: str = "default") -> PaperAccount:
    acct = session.scalar(select(PaperAccount).where(PaperAccount.name == name))
    if acct is None:
        acct = PaperAccount(
            name=name,
            starting_cash=settings.paper_starting_cash,
            cash=settings.paper_starting_cash,
        )
        session.add(acct)
        session.flush()
    return acct


def _price(symbol: str, fallback: float | None = None) -> float:
    try:
        p = get_market_backend().get_snapshot(symbol).price
        if p > 0:
            return float(p)
    except Exception:
        pass
    return float(fallback or 0.0)


def _positions(session: Session, account: PaperAccount) -> list[PaperPosition]:
    return list(
        session.scalars(select(PaperPosition).where(PaperPosition.account_id == account.id)).all()
    )


def positions_value(session: Session, account: PaperAccount) -> float:
    total = 0.0
    for pos in _positions(session, account):
        total += pos.shares * _price(pos.symbol, pos.avg_price)
    return total


def snapshot(session: Session, account: PaperAccount) -> PaperEquityPoint:
    pv = positions_value(session, account)
    point = PaperEquityPoint(
        account_id=account.id,
        cash=round(account.cash, 2),
        positions_value=round(pv, 2),
        equity=round(account.cash + pv, 2),
    )
    session.add(point)
    session.flush()
    return point


def _liquidate(session: Session, account: PaperAccount) -> None:
    for pos in _positions(session, account):
        price = _price(pos.symbol, pos.avg_price)
        proceeds = pos.shares * price
        realized = (price - pos.avg_price) * pos.shares
        account.cash += proceeds
        session.add(
            PaperTrade(
                account_id=account.id,
                symbol=pos.symbol,
                side="sell",
                shares=round(pos.shares, 4),
                price=round(price, 2),
                value=round(proceeds, 2),
                realized_pnl=round(realized, 2),
            )
        )
    session.execute(delete(PaperPosition).where(PaperPosition.account_id == account.id))
    session.flush()


def rebalance(
    session: Session,
    account: PaperAccount,
    top_n: int | None = None,
    run_id: int | None = None,
) -> dict[str, float | int | str]:
    """Liquidate, then equal-weight into the current top bullish opportunities."""
    top_n = top_n or settings.paper_top_n
    opps = [
        o
        for o in queries.top_opportunities(session, run_id=run_id, limit=200)
        if o.stance == "bullish"
    ][:top_n]
    if not opps:
        return {"status": "no_opportunities", "positions": 0}

    _liquidate(session, account)
    investable = account.cash
    alloc = investable / len(opps)

    opened = 0
    for opp in opps:
        symbol = opp.ticker.symbol
        price = _price(symbol, opp.price)
        if price <= 0:
            continue
        shares = alloc / price
        cost = shares * price
        account.cash -= cost
        session.add(
            PaperPosition(account_id=account.id, symbol=symbol, shares=shares, avg_price=price)
        )
        session.add(
            PaperTrade(
                account_id=account.id,
                symbol=symbol,
                side="buy",
                shares=round(shares, 4),
                price=round(price, 2),
                value=round(cost, 2),
            )
        )
        opened += 1

    session.flush()
    point = snapshot(session, account)
    log.info("paper.rebalanced", account=account.name, positions=opened, equity=point.equity)
    return {
        "status": "rebalanced",
        "positions": opened,
        "equity": point.equity,
        "cash": round(account.cash, 2),
    }


def mark_to_market(session: Session, account: PaperAccount) -> PaperEquityPoint:
    """Record a fresh equity snapshot at current prices."""
    return snapshot(session, account)
