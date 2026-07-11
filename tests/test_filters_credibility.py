"""Spam/bot filters and author credibility scoring."""

from __future__ import annotations

from datetime import UTC, datetime

from app.services.reddit.credibility import score_author
from app.services.reddit.filters import is_bot, is_spam, spam_probability
from app.services.reddit.schemas import RawAuthor, RawPost


def _post(title: str, body: str, author: RawAuthor, ratio: float = 0.9) -> RawPost:
    return RawPost(
        reddit_id="x1",
        subreddit="stocks",
        title=title,
        body=body,
        author=author,
        upvote_ratio=ratio,
        posted_at=datetime.now(UTC),
    )


def test_spam_post_flagged():
    spammer = RawAuthor(username="promo_bot_1234", account_age_days=3, karma=5)
    post = _post(
        "FREE STOCK SIGNALS 🔥🚀🚀🚀 join my telegram",
        "dm me guaranteed 1000% gains t.me/pumps link in bio",
        spammer,
        ratio=0.3,
    )
    assert spam_probability(post) >= 0.6
    assert is_spam(post)


def test_quality_post_not_flagged():
    good = RawAuthor(username="user_500", account_age_days=1200, karma=50_000, avg_upvotes=120)
    post = _post(
        "NVDA deep dive on datacenter demand",
        "Gross margins above 70% and Blackwell is supply constrained. Main risk is China.",
        good,
    )
    assert not is_spam(post)


def test_bot_detection_by_name_and_age():
    assert is_bot(RawAuthor(username="promo_bot_9999", account_age_days=2, karma=1))
    assert not is_bot(RawAuthor(username="value_investor", account_age_days=2000, karma=80_000))


def test_credibility_monotonic_in_reputation():
    newbie = score_author(RawAuthor(username="user_1", account_age_days=10, karma=5))
    veteran = score_author(
        RawAuthor(username="user_2", account_age_days=3000, karma=150_000, avg_upvotes=300)
    )
    assert veteran.score > newbie.score
    assert 0 <= newbie.score <= 100
    assert 0 <= veteran.score <= 100


def test_bot_author_penalized():
    res = score_author(RawAuthor(username="spam_bot_1", account_age_days=1, karma=0))
    assert res.is_bot
    assert res.spam_probability >= 0.8
