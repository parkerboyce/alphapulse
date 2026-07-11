"""End-to-end pipeline test against the mock backends."""

from __future__ import annotations

from app.models import (
    Analysis,
    Mention,
    NewsArticle,
    Opportunity,
    PipelineRun,
    RedditPost,
    ThemeSnapshot,
    TickerStat,
)
from app.models.enums import RunStatus
from app.pipelines import run_pipeline
from sqlalchemy import func, select


def test_pipeline_end_to_end(session):
    result = run_pipeline(
        session,
        subreddits=["stocks", "wallstreetbets"],
        post_limit=20,
        min_score=0.0,  # ensure opportunities are surfaced for the assertion
    )
    session.flush()

    assert result.posts_collected > 0
    assert result.posts_kept > 0
    assert result.posts_kept <= result.posts_collected  # spam/bots dropped
    assert result.analyses_created == result.posts_kept
    assert result.tickers_found > 0
    assert result.opportunities_created > 0

    run = session.get(PipelineRun, result.run_id)
    assert run.status == RunStatus.SUCCESS.value
    assert run.finished_at is not None

    # Persistence sanity
    assert session.scalar(select(func.count()).select_from(RedditPost)) > 0
    assert session.scalar(select(func.count()).select_from(Analysis)) == result.analyses_created
    assert session.scalar(select(func.count()).select_from(Mention)) > 0

    opps = list(session.scalars(select(Opportunity)))
    assert len(opps) == result.opportunities_created
    for opp in opps:
        assert 0.0 <= opp.score <= 100.0
        assert opp.ticker is not None
        assert "_raw" in opp.components  # explainable breakdown retained

    # Phase 3: opportunities carry market context + a direction-aware trade plan.
    for opp in opps:
        assert opp.technical_score is not None
        assert opp.fundamental_score is not None
        assert opp.entry and opp.stop_loss and opp.target_price
        if opp.stance == "bullish":
            assert opp.stop_loss < opp.entry < opp.target_price
        elif opp.stance == "bearish":
            assert opp.stop_loss > opp.entry > opp.target_price

    # Phase 4: news collected + corroboration recorded on opportunities.
    assert result.news_articles > 0
    assert session.scalar(select(func.count()).select_from(NewsArticle)) == result.news_articles
    for opp in opps:
        assert opp.news_count >= 0
        assert isinstance(opp.shared_catalysts, list)
        # Phase 5: no models trained in this run → predictions are empty.
        assert opp.ml_prediction == {}

    # Phase 2: clustering, velocity time series, and themes were produced.
    assert result.duplicate_clusters >= 0
    assert result.themes_detected >= 1
    assert session.scalar(select(func.count()).select_from(TickerStat)) == result.tickers_found
    assert session.scalar(select(func.count()).select_from(ThemeSnapshot)) == result.themes_detected
    # Every kept post was assigned to a cluster.
    unclustered = session.scalar(
        select(func.count())
        .select_from(RedditPost)
        .where(RedditPost.is_spam.is_(False), RedditPost.cluster_id.is_(None))
    )
    assert unclustered == 0


def test_pipeline_idempotent_on_dedup(session):
    """Running twice must not double-count the same reddit_ids."""
    run_pipeline(session, subreddits=["stocks"], post_limit=15, min_score=0.0)
    session.flush()
    posts_after_first = session.scalar(select(func.count()).select_from(RedditPost))

    run_pipeline(session, subreddits=["stocks"], post_limit=15, min_score=0.0)
    session.flush()
    posts_after_second = session.scalar(select(func.count()).select_from(RedditPost))

    assert posts_after_first == posts_after_second  # deterministic ids → deduped


def test_spam_is_stored_but_excluded_from_signals(session):
    run_pipeline(session, subreddits=["stocks"], post_limit=20, min_score=0.0)
    session.flush()
    spam_posts = session.scalar(
        select(func.count()).select_from(RedditPost).where(RedditPost.is_spam.is_(True))
    )
    # Mock feed always injects some spam; it must be persisted for audit.
    assert spam_posts >= 1
