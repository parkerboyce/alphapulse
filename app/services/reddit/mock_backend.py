"""Deterministic mock Reddit backend.

Generates realistic-looking submissions (DD, news, memes, questions, spam, a
bot) so the *entire* pipeline runs, is testable, and demos with zero API keys.
Output is deterministic per subreddit (seeded) so tests can assert on it.
"""

from __future__ import annotations

import hashlib
import random
from datetime import UTC, datetime, timedelta

from app.services.reddit.base import RedditBackend
from app.services.reddit.schemas import RawAuthor, RawComment, RawPost

# (title, body, expected_tickers) templates. Bodies deliberately mention
# tickers in prose so regex + LLM extraction have realistic input.
_TEMPLATES: list[tuple[str, str]] = [
    (
        "NVDA deep dive: why the datacenter ramp is only getting started",
        "Spent the weekend on NVDA's guidance. Data center revenue is compounding "
        "and Blackwell demand looks supply-constrained into next year. Gross margins "
        "north of 70%. I'm long calls and shares. Main risk is a China export shock.",
    ),
    (
        "MSTR is a leveraged BTC bet, change my mind",
        "MSTR keeps issuing converts to buy more BTC. If bitcoin runs, the premium to "
        "NAV expands and it's reflexive to the upside. If BTC dumps, watch out. This is "
        "not a stock, it's a bitcoin treasury company with a software business attached.",
    ),
    (
        "NBIS — the AI neocloud nobody is talking about yet",
        "NBIS (Nebius) is building GPU capacity fast. Revenue small but growth is "
        "triple digits. Backed by real infra. Speculative but the setup rhymes with "
        "early CoreWeave. Small position, high conviction on the theme.",
    ),
    (
        "Rate cuts are coming — small caps (IWM) about to rip?",
        "With the Fed signaling cuts, small caps have historically outperformed. IWM "
        "looks coiled. Also watching regional banks. Macro tailwind if the soft landing "
        "holds. Risk is sticky inflation forcing a pause.",
    ),
    (
        "AAPL is dead money until they ship real AI",
        "AAPL trades like a bond. Services are great but hardware is stagnating and "
        "their AI story is late. I trimmed. Not a short, just parking capital elsewhere "
        "like MSFT and GOOGL until Apple Intelligence actually matters.",
    ),
    (
        "Defense stocks (LMT, RTX) quietly breaking out",
        "Geopolitics keeps the order books full. LMT and RTX have strong backlogs and "
        "pay dividends. Boring compounders. Technical breakout above the 200day on both. "
        "Adding on any pullback.",
    ),
    (
        "🚀🚀 TSLA to the moon my wife's boyfriend said so 🚀🚀",
        "yolo'd my rent into TSLA weeklies lol. no dd. pure vibes. if it works im a "
        "genius if not i never posted this. 🦍💎🙌",
    ),
    (
        "Question: is PLTR overvalued at these multiples?",
        "New investor here. PLTR trades at a huge sales multiple. Is the growth enough "
        "to justify it? How do you all think about valuation for software names like "
        "this? Genuinely trying to learn.",
    ),
    (
        "SMCI technical setup — cup and handle forming",
        "SMCI printing a textbook cup and handle on the daily. RSI reset to 50, MACD "
        "about to cross. Volume drying up into the handle. Watching for a breakout over "
        "resistance with a stop below the base.",
    ),
    (
        "AMD is closing the gap on NVDA in AI accelerators",
        "AMD's MI300 ramp is real and the software stack is finally maturing. Data "
        "center GPU revenue is inflecting and gross margins are expanding. Cheaper than "
        "NVDA on forward earnings. Risk is execution and CUDA lock-in. Starter position.",
    ),
]

_SPAM_TEMPLATES: list[tuple[str, str]] = [
    (
        "FREE STOCK SIGNALS 🔥 join my telegram for 1000% gains",
        "dm me for the alpha, link in bio, guaranteed returns, dont miss out!!! "
        "t.me/pumpsignals join now before it's too late",
    ),
    (
        "I turned $500 into $50000 with this ONE trick",
        "click here to learn my secret system. limited spots. financial freedom awaits. "
        "www.totally-legit-course.example",
    ),
]


def _seed_for(subreddit: str) -> int:
    return int(hashlib.sha256(subreddit.lower().encode()).hexdigest(), 16) % (2**32)


class MockRedditBackend(RedditBackend):
    """In-memory generator of plausible Reddit submissions."""

    name = "mock"

    def fetch_new(self, subreddit: str, limit: int) -> list[RawPost]:
        rng = random.Random(_seed_for(subreddit))
        now = datetime.now(UTC)
        posts: list[RawPost] = []

        # ~15% of the feed is spam/low-quality so filters have something to catch.
        n_spam = max(1, limit // 7)
        pool = [("real", t) for t in _TEMPLATES] + [("spam", t) for t in _SPAM_TEMPLATES]

        for i in range(limit):
            if i < n_spam:
                kind, (title, body) = "spam", rng.choice(_SPAM_TEMPLATES)
            else:
                kind, (title, body) = rng.choice(pool)

            age_minutes = rng.randint(5, 60 * 12)
            posted_at = now - timedelta(minutes=age_minutes)
            post_id = f"{subreddit[:4]}_{_seed_for(subreddit)}_{i}"
            comments: list[RawComment] = []

            if kind == "spam":
                author = RawAuthor(
                    username=f"promo_bot_{rng.randint(1000, 9999)}",
                    account_age_days=rng.randint(1, 20),
                    karma=rng.randint(0, 50),
                    avg_upvotes=rng.uniform(0, 2),
                )
                upvotes = rng.randint(0, 5)
                ratio = rng.uniform(0.2, 0.5)
            else:
                author = RawAuthor(
                    username=f"user_{rng.randint(100, 999)}",
                    account_age_days=rng.randint(120, 3600),
                    karma=rng.randint(500, 200_000),
                    avg_upvotes=rng.uniform(5, 200),
                )
                upvotes = rng.randint(3, 5000)
                ratio = rng.uniform(0.6, 0.98)
                comments = self._make_comments(rng, post_id, posted_at, rng.randint(0, 4))

            posts.append(
                RawPost(
                    reddit_id=post_id,
                    subreddit=subreddit,
                    title=title,
                    body=body,
                    url=f"https://reddit.com/r/{subreddit}/comments/{i}",
                    author=author,
                    upvotes=upvotes,
                    upvote_ratio=round(ratio, 3),
                    num_comments=len(comments) + rng.randint(0, 50),
                    awards=rng.randint(0, 3) if kind == "real" else 0,
                    posted_at=posted_at,
                    comments=comments,
                )
            )
        return posts

    @staticmethod
    def _make_comments(
        rng: random.Random, post_id: str, post_time: datetime, n: int
    ) -> list[RawComment]:
        snippets = [
            "Great write-up, adding to my watchlist.",
            "Disagree — the valuation already prices this in.",
            "What's your stop loss here?",
            "Been holding since last quarter, thesis intact.",
            "Source on the margin numbers?",
        ]
        out: list[RawComment] = []
        for j in range(n):
            out.append(
                RawComment(
                    reddit_id=f"{post_id}_c{j}",
                    author=f"user_{rng.randint(100, 999)}",
                    body=rng.choice(snippets),
                    upvotes=rng.randint(0, 200),
                    posted_at=post_time + timedelta(minutes=rng.randint(1, 120)),
                )
            )
        return out
