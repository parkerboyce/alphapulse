"""Reddit-domain ORM models: authors, posts, comments."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base, TimestampMixin
from app.models.enums import ContentType


class Author(Base, TimestampMixin):
    """A Reddit author with a derived credibility profile."""

    __tablename__ = "authors"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    account_age_days: Mapped[int] = mapped_column(Integer, default=0)
    karma: Mapped[int] = mapped_column(Integer, default=0)
    avg_upvotes: Mapped[float] = mapped_column(Float, default=0.0)
    credibility_score: Mapped[float] = mapped_column(Float, default=0.0)  # 0-100
    spam_probability: Mapped[float] = mapped_column(Float, default=0.0)  # 0-1
    is_bot: Mapped[bool] = mapped_column(Boolean, default=False)

    posts: Mapped[list[RedditPost]] = relationship(back_populates="author")


class RedditPost(Base, TimestampMixin):
    """A submission pulled from a monitored subreddit."""

    __tablename__ = "reddit_posts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    reddit_id: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    subreddit: Mapped[str] = mapped_column(String(64), index=True)
    title: Mapped[str] = mapped_column(String(512))
    body: Mapped[str] = mapped_column(Text, default="")
    url: Mapped[str] = mapped_column(String(1024), default="")

    author_id: Mapped[int | None] = mapped_column(ForeignKey("authors.id"), index=True)
    author: Mapped[Author | None] = relationship(back_populates="posts")

    upvotes: Mapped[int] = mapped_column(Integer, default=0)
    upvote_ratio: Mapped[float] = mapped_column(Float, default=0.0)
    num_comments: Mapped[int] = mapped_column(Integer, default=0)
    awards: Mapped[int] = mapped_column(Integer, default=0)
    posted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)

    # Enrichment
    content_type: Mapped[str] = mapped_column(String(32), default=ContentType.UNKNOWN.value)
    is_spam: Mapped[bool] = mapped_column(Boolean, default=False)
    cluster_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    extra: Mapped[dict] = mapped_column(JSON, default=dict)

    comments: Mapped[list[RedditComment]] = relationship(
        back_populates="post", cascade="all, delete-orphan"
    )


class RedditComment(Base, TimestampMixin):
    """A comment on a tracked post (Phase 1 collects a shallow sample)."""

    __tablename__ = "reddit_comments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    reddit_id: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    post_id: Mapped[int] = mapped_column(ForeignKey("reddit_posts.id"), index=True)
    post: Mapped[RedditPost] = relationship(back_populates="comments")

    author_id: Mapped[int | None] = mapped_column(ForeignKey("authors.id"))
    body: Mapped[str] = mapped_column(Text, default="")
    upvotes: Mapped[int] = mapped_column(Integer, default=0)
    posted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
