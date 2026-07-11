"""Mock LLM analysis and content classification."""

from __future__ import annotations

from datetime import UTC, datetime

from app.models.enums import ContentType, Stance
from app.services.llm import MockLLMBackend
from app.services.reddit.classifier import classify_content
from app.services.reddit.schemas import RawAuthor, RawPost


def _post(title: str, body: str) -> RawPost:
    return RawPost(
        reddit_id="p1",
        subreddit="stocks",
        title=title,
        body=body,
        author=RawAuthor(username="user_1", account_age_days=1000, karma=10_000),
        upvotes=500,
        upvote_ratio=0.95,
        num_comments=40,
        posted_at=datetime.now(UTC),
    )


def test_llm_detects_bullish_stance_and_tickers():
    post = _post(
        "NVDA long thesis",
        "I'm long NVDA calls, demand is compounding, breakout imminent, huge upside.",
    )
    result = MockLLMBackend().analyze_post(post, ["NVDA"])
    assert result.stance == Stance.BULLISH
    assert "NVDA" in result.tickers
    assert 0.0 <= result.confidence <= 1.0
    assert 0.0 <= result.quality_score <= 100.0


def test_llm_detects_bearish_stance():
    post = _post(
        "AAPL is dead money",
        "I trimmed AAPL, overvalued, downside risk, might dump. Not a short though.",
    )
    result = MockLLMBackend().analyze_post(post, ["AAPL"])
    assert result.stance == Stance.BEARISH


def test_llm_meme_gets_low_quality():
    post = _post("TSLA 🚀🚀 yolo", "yolo my rent into TSLA weeklies 💎🙌 wife's boyfriend said")
    result = MockLLMBackend().analyze_post(post, ["TSLA"])
    assert result.quality_score < 40


def test_llm_output_is_deterministic():
    post = _post("MSTR bitcoin treasury", "MSTR is a leveraged BTC bet, reflexive upside.")
    a = MockLLMBackend().analyze_post(post, ["MSTR", "BTC"])
    b = MockLLMBackend().analyze_post(post, ["MSTR", "BTC"])
    assert a.model_dump() == b.model_dump()


def test_classifier_ta_vs_meme():
    ta = _post(
        "SMCI setup",
        "cup and handle forming, RSI reset, MACD cross, breakout over resistance",
    )
    assert classify_content(ta) == ContentType.TECHNICAL_ANALYSIS

    meme = _post("TSLA 🚀", "yolo tendies moon 🚀💎🙌")
    assert classify_content(meme) == ContentType.MEME
