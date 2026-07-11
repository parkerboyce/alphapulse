"""Small upsert helpers used by the pipeline.

Kept separate from orchestration so the pipeline reads as a clear sequence of
stages and the DB idioms live in one place.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Author, RedditPost, Ticker
from app.services.reddit.credibility import CredibilityResult
from app.services.reddit.schemas import RawAuthor
from app.services.reddit.ticker_extraction import classify_symbol


def upsert_author(session: Session, raw: RawAuthor, cred: CredibilityResult) -> Author:
    author = session.scalar(select(Author).where(Author.username == raw.username))
    if author is None:
        author = Author(username=raw.username)
        session.add(author)
    author.account_age_days = raw.account_age_days
    author.karma = raw.karma
    author.avg_upvotes = raw.avg_upvotes
    author.credibility_score = cred.score
    author.spam_probability = cred.spam_probability
    author.is_bot = cred.is_bot
    session.flush()
    return author


def get_or_create_ticker(session: Session, symbol: str) -> Ticker:
    symbol = symbol.upper()
    ticker = session.scalar(select(Ticker).where(Ticker.symbol == symbol))
    if ticker is None:
        ticker = Ticker(symbol=symbol, asset_type=classify_symbol(symbol).value)
        session.add(ticker)
        session.flush()
    return ticker


def post_exists(session: Session, reddit_id: str) -> bool:
    stmt = select(RedditPost.id).where(RedditPost.reddit_id == reddit_id)
    return session.scalar(stmt) is not None
