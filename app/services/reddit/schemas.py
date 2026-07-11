"""Transport DTOs for Reddit data.

These are backend-agnostic: both the mock and live (PRAW) backends emit these,
and the pipeline persists them into ORM models. Keeping them separate from the
ORM keeps the ingestion boundary clean and easy to test.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class RawAuthor(BaseModel):
    username: str
    account_age_days: int = 0
    karma: int = 0
    avg_upvotes: float = 0.0


class RawComment(BaseModel):
    reddit_id: str
    author: str
    body: str = ""
    upvotes: int = 0
    posted_at: datetime


class RawPost(BaseModel):
    reddit_id: str
    subreddit: str
    title: str
    body: str = ""
    url: str = ""
    author: RawAuthor
    upvotes: int = 0
    upvote_ratio: float = 0.0
    num_comments: int = 0
    awards: int = 0
    posted_at: datetime
    comments: list[RawComment] = Field(default_factory=list)
