"""Paper-trading account flows."""

from __future__ import annotations

from app.config import settings
from app.models import PaperEquityPoint, PaperPosition, PaperTrade
from app.pipelines import run_pipeline
from app.services.portfolio import (
    get_or_create_account,
    mark_to_market,
    rebalance,
)
from sqlalchemy import func, select


def _seed_opportunities(session) -> None:
    run_pipeline(session, subreddits=["stocks", "wallstreetbets"], post_limit=25, min_score=0)
    session.flush()


def test_account_starts_with_cash(session):
    acct = get_or_create_account(session)
    assert acct.cash == settings.paper_starting_cash
    assert acct.starting_cash == settings.paper_starting_cash


def test_rebalance_opens_positions_and_deploys_cash(session):
    _seed_opportunities(session)
    acct = get_or_create_account(session)
    summary = rebalance(session, acct, top_n=5)
    session.flush()

    assert summary["status"] == "rebalanced"
    assert summary["positions"] >= 1
    n_pos = session.scalar(select(func.count()).select_from(PaperPosition))
    assert n_pos == summary["positions"]
    # Nearly fully invested (equal-weight, negligible rounding cash).
    assert acct.cash < settings.paper_starting_cash * 0.05
    # Equity is conserved through the rebalance (buys at current prices).
    point = session.scalars(select(PaperEquityPoint)).all()[-1]
    assert abs(point.equity - settings.paper_starting_cash) < settings.paper_starting_cash * 0.02


def test_second_rebalance_records_sells(session):
    _seed_opportunities(session)
    acct = get_or_create_account(session)
    rebalance(session, acct, top_n=5)
    session.flush()
    rebalance(session, acct, top_n=3)  # liquidate then re-enter
    session.flush()

    sells = session.scalar(
        select(func.count()).select_from(PaperTrade).where(PaperTrade.side == "sell")
    )
    assert sells >= 5


def test_rebalance_without_opportunities_is_noop(session):
    acct = get_or_create_account(session)
    summary = rebalance(session, acct)
    assert summary["status"] == "no_opportunities"


def test_mark_to_market_snapshots_equity(session):
    _seed_opportunities(session)
    acct = get_or_create_account(session)
    rebalance(session, acct, top_n=4)
    before = session.scalar(select(func.count()).select_from(PaperEquityPoint))
    mark_to_market(session, acct)
    after = session.scalar(select(func.count()).select_from(PaperEquityPoint))
    assert after == before + 1
