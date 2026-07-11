"""Spam and bot heuristics.

Deterministic, explainable rules (no ML in Phase 1). Each function returns a
score in [0, 1] plus a boolean decision at a documented threshold so the
pipeline can both filter and record *why*.
"""

from __future__ import annotations

import re

from app.services.reddit.schemas import RawAuthor, RawPost

_SPAM_PHRASES = (
    "telegram",
    "t.me",
    "dm me",
    "join my",
    "free signals",
    "guaranteed",
    "1000%",
    "financial freedom",
    "link in bio",
    "limited spots",
    "click here",
    "make money fast",
    "get rich",
    "pump",
    "signal group",
)
_EMOJI = re.compile("[\U0001f300-\U0001faff\U00002600-\U000027bf\U0001f000-\U0001f0ff]")
_BOT_NAME = re.compile(r"(bot|_bot_|autoposter|promo_bot|shill)", re.IGNORECASE)


def spam_probability(post: RawPost) -> float:
    """Likelihood a post is spam/promotional, in [0, 1]."""
    text = f"{post.title} {post.body}".lower()
    score = 0.0

    hits = sum(1 for p in _SPAM_PHRASES if p in text)
    score += min(0.6, hits * 0.25)

    # Emoji density (memes are fine; walls of rockets in promos are not).
    emojis = len(_EMOJI.findall(post.title + post.body))
    if emojis >= 4:
        score += 0.2

    # New, low-karma authors with low engagement.
    a = post.author
    if a.account_age_days < 30 and a.karma < 100:
        score += 0.3
    if post.upvote_ratio and post.upvote_ratio < 0.5:
        score += 0.15

    return round(min(1.0, score), 3)


def is_spam(post: RawPost, threshold: float = 0.6) -> bool:
    return spam_probability(post) >= threshold


def is_bot(author: RawAuthor, threshold: float = 0.6) -> bool:
    """Heuristic bot detection from username + account shape."""
    score = 0.0
    if _BOT_NAME.search(author.username):
        score += 0.6
    if author.account_age_days < 14 and author.karma < 50:
        score += 0.4
    if re.fullmatch(r"[a-z]+_?\d{3,}", author.username or ""):
        score += 0.2
    return score >= threshold
