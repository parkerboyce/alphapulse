"""The core AlphaPulse pipeline.

Collect → filter (spam/bot) → classify → extract tickers → LLM analyze → persist
→ cluster duplicates → dedupe → mention velocity → theme detection →
market data (technicals + fundamentals) → news corroboration → score → surface
opportunities. Runs against a single DB session and records a
:class:`PipelineRun` audit row with per-stage counts.

Reddit is treated as ONE noisy alternative-data input; the score blends it with
LLM quality, author credibility, engagement, cross-run mention velocity, market
technicals + fundamentals, and news corroboration. A later phase adds ML.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.config import settings
from app.core import get_logger
from app.database.base import utcnow
from app.ml import has_models, predict_returns
from app.models import (
    Analysis,
    Mention,
    NewsArticle,
    Opportunity,
    PipelineRun,
    RedditComment,
    RedditPost,
)
from app.models.enums import AssetType, MentionSource, RunStatus, Stance
from app.pipelines.clustering import (
    cluster_posts,
    count_duplicate_clusters,
    dedupe_signals_by_cluster,
)
from app.pipelines.persistence import (
    get_or_create_ticker,
    post_exists,
    upsert_author,
)
from app.pipelines.velocity import compute_and_store_velocity
from app.services.llm import get_llm_backend
from app.services.market.context import build_market_context
from app.services.market.schemas import MarketContext
from app.services.news import corroborate, get_news_backend
from app.services.news.schemas import NewsArticle as NewsArticleDTO
from app.services.reddit import (
    classify_content,
    classify_symbol,
    extract_tickers,
    get_reddit_backend,
    is_spam,
    score_author,
)
from app.services.scoring import PostSignal, score_ticker
from app.services.themes import ThemeDoc, detect_and_store_themes

log = get_logger(__name__)


@dataclass
class PipelineResult:
    run_id: int
    posts_collected: int
    posts_kept: int
    tickers_found: int
    analyses_created: int
    opportunities_created: int
    duplicate_clusters: int = 0
    themes_detected: int = 0
    emerging_themes: int = 0
    news_articles: int = 0


def run_pipeline(
    session: Session,
    subreddits: list[str] | None = None,
    post_limit: int | None = None,
    min_score: float | None = None,
) -> PipelineResult:
    """Execute one full pipeline pass and persist all artifacts."""
    subreddits = subreddits or settings.subreddit_list
    post_limit = post_limit or settings.pipeline_post_limit
    min_score = settings.opportunity_min_score if min_score is None else min_score

    reddit = get_reddit_backend()
    llm = get_llm_backend()

    run = PipelineRun(started_at=utcnow(), status=RunStatus.RUNNING.value)
    session.add(run)
    session.flush()
    log.info("pipeline.start", run_id=run.id, subreddits=subreddits, limit=post_limit)

    collected = 0
    kept = 0
    analyses = 0
    signals: dict[str, list[PostSignal]] = defaultdict(list)
    ticker_ids: dict[str, int] = {}
    id_to_post: dict[int, RedditPost] = {}
    kept_texts: list[tuple[int, str]] = []  # (post_id, text) for clustering
    theme_docs: list[ThemeDoc] = []

    for sub in subreddits:
        try:
            raw_posts = reddit.fetch_new(sub, post_limit)
        except Exception as exc:
            log.warning("pipeline.subreddit_failed", subreddit=sub, error=str(exc))
            continue

        for raw in raw_posts:
            collected += 1
            if post_exists(session, raw.reddit_id):
                continue

            cred = score_author(raw.author)
            spammy = is_spam(raw)
            author = upsert_author(session, raw.author, cred)

            content_type = classify_content(raw)
            post = RedditPost(
                reddit_id=raw.reddit_id,
                subreddit=raw.subreddit,
                title=raw.title,
                body=raw.body,
                url=raw.url,
                author_id=author.id,
                upvotes=raw.upvotes,
                upvote_ratio=raw.upvote_ratio,
                num_comments=raw.num_comments,
                awards=raw.awards,
                posted_at=raw.posted_at,
                content_type=content_type.value,
                is_spam=spammy or cred.is_bot,
                extra={"spam_probability": cred.spam_probability},
            )
            session.add(post)
            session.flush()

            for c in raw.comments:
                session.add(
                    RedditComment(
                        reddit_id=c.reddit_id,
                        post_id=post.id,
                        body=c.body,
                        upvotes=c.upvotes,
                        posted_at=c.posted_at,
                    )
                )

            # Drop spam/bot content from signal generation (still stored for audit).
            if post.is_spam:
                continue
            kept += 1
            id_to_post[post.id] = post
            text = f"{raw.title} {raw.body}"
            kept_texts.append((post.id, text))

            regex_tickers = extract_tickers(text)
            result = llm.analyze_post(raw, sorted(regex_tickers))
            analyses += 1
            net_sentiment = result.sentiment.bullish - result.sentiment.bearish

            session.add(
                Analysis(
                    post_id=post.id,
                    summary=result.summary,
                    stance=result.stance.value,
                    confidence=result.confidence,
                    sentiment_bullish=result.sentiment.bullish,
                    sentiment_bearish=result.sentiment.bearish,
                    sentiment_neutral=result.sentiment.neutral,
                    conviction=result.sentiment.conviction,
                    urgency=result.sentiment.urgency,
                    emotion=result.sentiment.emotion,
                    horizon=result.horizon,
                    catalysts=result.catalysts,
                    risks=result.risks,
                    industries=result.industries,
                    themes=result.themes,
                    key_metrics=result.key_metrics,
                    reasoning=result.reasoning,
                    quality_score=result.quality_score,
                    model_name=result.model_name,
                )
            )

            # Persist mentions (regex + LLM-surfaced) and accumulate signals.
            # Equities-only: ignore ETFs and any non-equity symbols.
            all_tickers = {
                s
                for s in (set(result.tickers) | regex_tickers)
                if classify_symbol(s) == AssetType.EQUITY
            }
            for symbol in all_tickers:
                ticker = get_or_create_ticker(session, symbol)
                ticker_ids[symbol] = ticker.id
                source = MentionSource.REGEX if symbol in regex_tickers else MentionSource.LLM
                session.add(Mention(post_id=post.id, ticker_id=ticker.id, source=source.value))
                signals[symbol].append(
                    PostSignal(
                        post_id=post.id,
                        stance=result.stance,
                        confidence=result.confidence,
                        bullish=result.sentiment.bullish,
                        bearish=result.sentiment.bearish,
                        conviction=result.sentiment.conviction,
                        quality_score=result.quality_score,
                        credibility=cred.score,
                        upvotes=raw.upvotes,
                        num_comments=raw.num_comments,
                        posted_at=raw.posted_at,
                        author=raw.author.username,
                        catalysts=result.catalysts,
                        risks=result.risks,
                        themes=result.themes,
                        summary=result.summary,
                    )
                )

            theme_docs.append(
                ThemeDoc(
                    post_id=post.id,
                    text=text,
                    tickers=sorted(all_tickers),
                    net_sentiment=net_sentiment,
                )
            )

    # --- Cluster near-duplicate posts and annotate rows ---
    cluster_map = cluster_posts(kept_texts)
    for post_id, cluster_id in cluster_map.items():
        id_to_post[post_id].cluster_id = cluster_id
    duplicate_clusters = count_duplicate_clusters(cluster_map)

    # Collapse each ticker's signals to one-per-cluster (anti-duplication).
    for symbol in list(signals):
        signals[symbol] = dedupe_signals_by_cluster(signals[symbol], cluster_map)

    # --- Cross-run mention velocity (persists TickerStat time series) ---
    velocity_scores = compute_and_store_velocity(session, run.id, signals, ticker_ids)

    # --- Emerging-theme detection (persists ThemeSnapshot rows) ---
    themes = detect_and_store_themes(session, run.id, theme_docs)
    emerging = sum(1 for t in themes if t.is_emerging)

    # --- Aggregate & score per ticker (velocity- + market- + news-aware) ---
    news_backend = get_news_backend()
    ml_available = has_models(session)  # attach return forecasts if models exist
    news_seen: set[str] = set()
    news_total = 0
    opportunities = 0

    for symbol, sigs in signals.items():
        velocity = velocity_scores.get(symbol)
        # Preliminary pass fixes the stance; market + news confirm/deny it.
        stance = score_ticker(sigs, cross_run_velocity=velocity).stance
        market = build_market_context(symbol, stance)
        tech = market.technical_score if market else None
        fund = market.fundamental_score if market else None

        # News corroboration: does reported news agree with the Reddit thesis?
        try:
            articles = news_backend.fetch_for_ticker(symbol, settings.news_per_ticker)
        except Exception as exc:
            log.warning("news.fetch_failed", symbol=symbol, error=str(exc))
            articles = []
        corro = corroborate(symbol, stance, _top(sigs, "catalysts", limit=10), articles)
        news_score = corro.score if articles else None

        for art in articles:
            if art.external_id in news_seen:
                continue
            news_seen.add(art.external_id)
            session.add(
                NewsArticle(
                    run_id=run.id,
                    external_id=art.external_id,
                    source=art.source,
                    title=art.title,
                    summary=art.summary,
                    url=art.url,
                    published_at=art.published_at,
                    lean=art.lean.value,
                    tickers=art.tickers,
                )
            )
            news_total += 1

        scored = score_ticker(
            sigs,
            cross_run_velocity=velocity,
            technical=tech,
            fundamental=fund,
            news=news_score,
        )
        if scored.score < min_score:
            continue

        confidence = round(max(0.0, min(0.99, scored.confidence + corro.confidence_boost)), 3)
        ml_pred = predict_returns(session, symbol) if ml_available else {}
        best = max(sigs, key=lambda s: s.quality_score)
        session.add(
            Opportunity(
                run_id=run.id,
                ticker_id=ticker_ids[symbol],
                score=scored.score,
                components=scored.weighted | {"_raw": scored.components},
                stance=scored.stance.value,
                confidence=confidence,
                summary=best.summary,
                catalysts=_top(sigs, "catalysts"),
                risks=_top(sigs, "risks"),
                themes=_top(sigs, "themes"),
                num_mentions=scored.num_mentions,
                supporting_post_ids=[s.post_id for s in sigs],
                technical_score=tech,
                fundamental_score=fund,
                sector=market.snapshot.sector if market else None,
                price=market.technicals.price if market else None,
                entry=market.levels.entry if market else None,
                stop_loss=market.levels.stop_loss if market else None,
                target_price=market.levels.target_price if market else None,
                market=_market_payload(market) if market else {},
                news_score=news_score,
                news_count=corro.news_count,
                news_corroborates=corro.corroborates,
                shared_catalysts=corro.shared_catalysts,
                supporting_news=_supporting_news(articles, stance),
                ml_prediction=ml_pred,
            )
        )
        opportunities += 1

    run.finished_at = utcnow()
    run.status = RunStatus.SUCCESS.value
    run.posts_collected = collected
    run.posts_kept = kept
    run.tickers_found = len(signals)
    run.analyses_created = analyses
    run.opportunities_created = opportunities
    run.duplicate_clusters = duplicate_clusters
    run.themes_detected = len(themes)
    run.emerging_themes = emerging
    run.news_articles = news_total
    session.flush()

    log.info(
        "pipeline.done",
        run_id=run.id,
        collected=collected,
        kept=kept,
        tickers=len(signals),
        analyses=analyses,
        opportunities=opportunities,
        duplicate_clusters=duplicate_clusters,
        themes=len(themes),
        emerging=emerging,
        news=news_total,
    )
    return PipelineResult(
        run_id=run.id,
        posts_collected=collected,
        posts_kept=kept,
        tickers_found=len(signals),
        analyses_created=analyses,
        opportunities_created=opportunities,
        duplicate_clusters=duplicate_clusters,
        themes_detected=len(themes),
        emerging_themes=emerging,
        news_articles=news_total,
    )


def _supporting_news(articles: list[NewsArticleDTO], stance: Stance, limit: int = 4) -> list[dict]:
    """Pick a few representative articles for the opportunity card (agreeing first)."""
    ordered = sorted(articles, key=lambda a: a.lean != stance)  # agreeing first
    return [
        {"title": a.title, "source": a.source, "url": a.url, "lean": a.lean.value}
        for a in ordered[:limit]
    ]


def _market_payload(mc: MarketContext) -> dict:
    """Flatten the market context into a JSON blob for the opportunity card."""
    t, s, f, lv = mc.technicals, mc.snapshot, mc.fundamentals, mc.levels
    return {
        "sector": s.sector,
        "market_cap": s.market_cap,
        "beta": s.beta,
        "week52_high": s.week52_high,
        "week52_low": s.week52_low,
        "week52_position": t.week52_position,
        "volatility": s.volatility,
        "rsi_14": t.rsi_14,
        "macd_hist": t.macd_hist,
        "adx_14": t.adx_14,
        "atr_14": t.atr_14,
        "sma_50": t.sma_50,
        "sma_200": t.sma_200,
        "ret_20d": t.ret_20d,
        "ret_60d": t.ret_60d,
        "pe": f.pe,
        "ps": f.ps,
        "ev_ebitda": f.ev_ebitda,
        "revenue_growth": f.revenue_growth,
        "eps_growth": f.eps_growth,
        "gross_margin": f.gross_margin,
        "roe": f.roe,
        "roic": f.roic,
        "rr_ratio": lv.rr_ratio,
    }


def _top(signals: list[PostSignal], field_name: str, limit: int = 5) -> list[str]:
    """Merge a list-valued field across signals, de-duped, capped."""
    seen: set[str] = set()
    out: list[str] = []
    for s in signals:
        for item in getattr(s, field_name):
            key = item.strip().lower()
            if key and key not in seen:
                seen.add(key)
                out.append(item.strip())
            if len(out) >= limit:
                return out
    return out


# Convenience for the neutral-stance import in callers/tests.
NEUTRAL = Stance.NEUTRAL
