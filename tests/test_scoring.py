"""Opportunity scoring: bounds, explainability, and sensible ordering."""

from __future__ import annotations

from datetime import UTC, datetime

from app.models.enums import Stance
from app.services.scoring import PostSignal, score_ticker


def _signal(**kw) -> PostSignal:
    base = dict(
        post_id=1,
        stance=Stance.BULLISH,
        confidence=0.8,
        bullish=0.8,
        bearish=0.1,
        conviction=0.7,
        quality_score=80.0,
        credibility=70.0,
        upvotes=1000,
        num_comments=50,
        posted_at=datetime.now(UTC),
    )
    base.update(kw)
    return PostSignal(**base)  # type: ignore[arg-type]


def test_empty_signals():
    res = score_ticker([])
    assert res.score == 0.0
    assert res.num_mentions == 0


def test_score_within_bounds_and_explained():
    res = score_ticker([_signal(), _signal(post_id=2)])
    assert 0.0 <= res.score <= 100.0
    assert set(res.components) == {
        "sentiment",
        "llm_quality",
        "credibility",
        "engagement",
        "mention_velocity",
    }
    # Weighted contributions sum to the master score.
    assert abs(sum(res.weighted.values()) - res.score) < 0.2


def test_strong_signal_beats_weak_signal():
    strong = score_ticker([_signal(post_id=i) for i in range(5)])
    weak = score_ticker(
        [_signal(quality_score=20, credibility=10, conviction=0.1, upvotes=2, num_comments=0)]
    )
    assert strong.score > weak.score


def test_stance_follows_conviction_weighted_vote():
    bearish = score_ticker(
        [
            _signal(stance=Stance.BEARISH, conviction=0.9, bearish=0.9, bullish=0.1),
            _signal(stance=Stance.BULLISH, conviction=0.1),
        ]
    )
    assert bearish.stance == Stance.BEARISH


def test_market_components_join_the_blend():
    base = score_ticker([_signal()])
    withmkt = score_ticker([_signal()], technical=90.0, fundamental=80.0)

    assert set(base.components) == {
        "sentiment",
        "llm_quality",
        "credibility",
        "engagement",
        "mention_velocity",
    }
    assert "technical" in withmkt.components
    assert "fundamental" in withmkt.components
    # Weighted contributions still sum to the master score (renormalized weights).
    assert abs(sum(withmkt.weighted.values()) - withmkt.score) < 0.2


def test_strong_market_lifts_score():
    weakmkt = score_ticker([_signal()], technical=10.0, fundamental=10.0)
    strongmkt = score_ticker([_signal()], technical=95.0, fundamental=95.0)
    assert strongmkt.score > weakmkt.score
