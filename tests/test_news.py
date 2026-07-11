"""News backend + Reddit↔news corroboration."""

from __future__ import annotations

from datetime import UTC, datetime

from app.models.enums import Stance
from app.services.news import MockNewsBackend, corroborate
from app.services.news.schemas import NewsArticle


def _article(lean: Stance, title: str = "generic headline", i: int = 0) -> NewsArticle:
    return NewsArticle(
        external_id=f"x{i}",
        source="Reuters",
        title=title,
        summary=title,
        published_at=datetime.now(UTC),
        tickers=["NVDA"],
        lean=lean,
    )


def test_mock_news_deterministic_and_curated_lean():
    a = MockNewsBackend().fetch_for_ticker("NVDA", 5)
    b = MockNewsBackend().fetch_for_ticker("NVDA", 5)
    assert len(a) == 5
    assert [x.title for x in a] == [x.title for x in b]
    # NVDA is curated bullish → majority of articles lean bullish.
    bull = sum(1 for x in a if x.lean == Stance.BULLISH)
    assert bull >= 3


def test_corroboration_agrees_and_boosts_confidence():
    articles = [_article(Stance.BULLISH, i=i) for i in range(5)]
    c = corroborate("NVDA", Stance.BULLISH, ["strong demand"], articles)
    assert c.agreeing == 5
    assert c.conflicting == 0
    assert c.corroborates is True
    assert c.confidence_boost > 0
    assert c.score > 50


def test_corroboration_conflicts_reduces_confidence():
    articles = [_article(Stance.BEARISH, i=i) for i in range(5)]
    c = corroborate("NVDA", Stance.BULLISH, ["demand"], articles)
    assert c.conflicting == 5
    assert c.corroborates is False
    assert c.confidence_boost < 0


def test_shared_catalysts_detected():
    articles = [
        _article(Stance.BULLISH, "NVDA datacenter demand accelerates", 0),
        _article(Stance.BULLISH, "Guidance raised on datacenter strength", 1),
    ]
    c = corroborate("NVDA", Stance.BULLISH, ["datacenter guidance"], articles)
    assert "datacenter" in c.shared_catalysts


def test_no_news_is_neutral():
    c = corroborate("NVDA", Stance.BULLISH, ["demand"], [])
    assert c.news_count == 0
    assert c.score == 0.0
    assert c.confidence_boost == 0.0
