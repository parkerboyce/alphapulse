"""Ticker universe and post→ticker mentions."""

from __future__ import annotations

from sqlalchemy import ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base, TimestampMixin
from app.models.enums import AssetType, MentionSource


class Ticker(Base, TimestampMixin):
    """A tradable symbol referenced in discussion."""

    __tablename__ = "tickers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    symbol: Mapped[str] = mapped_column(String(16), unique=True, index=True)
    name: Mapped[str | None] = mapped_column(String(256), nullable=True)
    asset_type: Mapped[str] = mapped_column(String(16), default=AssetType.EQUITY.value)

    mentions: Mapped[list[Mention]] = relationship(back_populates="ticker")


class Mention(Base, TimestampMixin):
    """A single (post, ticker) reference, tagged by how it was extracted."""

    __tablename__ = "mentions"
    __table_args__ = (UniqueConstraint("post_id", "ticker_id", name="uq_mention_post_ticker"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    post_id: Mapped[int] = mapped_column(ForeignKey("reddit_posts.id"), index=True)
    ticker_id: Mapped[int] = mapped_column(ForeignKey("tickers.id"), index=True)
    source: Mapped[str] = mapped_column(String(16), default=MentionSource.REGEX.value)

    ticker: Mapped[Ticker] = relationship(back_populates="mentions")
