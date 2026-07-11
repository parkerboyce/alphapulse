"""Master opportunity score.

Aggregates every post-level signal for a ticker into a single 0-100 score plus a
fully explainable component breakdown. Weights are configurable and normalized
(``settings.score_weights``).

Direction (bullish/bearish) is reported separately as ``stance`` — the score
measures *signal strength/quality*, not direction, so both long and short ideas
can rank highly and be acted on appropriately downstream.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime

from app.config import settings
from app.models.enums import Stance


@dataclass
class PostSignal:
    """One post's contribution to a ticker's opportunity."""

    post_id: int
    stance: Stance
    confidence: float
    bullish: float
    bearish: float
    conviction: float
    quality_score: float  # 0-100
    credibility: float  # 0-100
    upvotes: int
    num_comments: int
    posted_at: datetime
    author: str = ""
    catalysts: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    themes: list[str] = field(default_factory=list)
    summary: str = ""


@dataclass
class OpportunityScore:
    score: float  # 0-100 master
    components: dict[str, float]  # each 0-100, pre-weighting
    weighted: dict[str, float]  # each component's contribution to master
    stance: Stance
    confidence: float
    num_mentions: int


def _log_norm(value: float, ceiling: float) -> float:
    if value <= 0:
        return 0.0
    return min(1.0, math.log1p(value) / math.log1p(ceiling))


def _recency_weight(posted_at: datetime, half_life_hours: float = 12.0) -> float:
    """Exponential recency decay in [0, 1]; newer posts weigh more."""
    now = datetime.now(UTC)
    if posted_at.tzinfo is None:
        posted_at = posted_at.replace(tzinfo=UTC)
    age_h = max(0.0, (now - posted_at).total_seconds() / 3600.0)
    return 0.5 ** (age_h / half_life_hours)


def score_ticker(
    signals: list[PostSignal],
    cross_run_velocity: float | None = None,
    technical: float | None = None,
    fundamental: float | None = None,
    news: float | None = None,
) -> OpportunityScore:
    """Compute the master opportunity score for one ticker's signals.

    ``cross_run_velocity`` (0-100, optional) is the run-over-run acceleration; it
    *replaces* the within-run recency velocity when present.

    ``technical`` / ``fundamental`` (0-100, optional) are the market-based
    ratings (Phase 3). When present they join the weighted blend; when absent
    (e.g. a non-tradable symbol) the weights renormalize over the components that
    *are* present — so Phase 1/2 behavior is preserved exactly when they're
    omitted, and Reddit is never the sole signal when they're supplied.
    """
    if not signals:
        return OpportunityScore(0.0, {}, {}, Stance.NEUTRAL, 0.0, 0)

    n = len(signals)

    # --- Component: sentiment strength (conviction-weighted directional) ---
    sentiment = 100.0 * (sum(s.conviction * max(s.bullish, s.bearish) for s in signals) / n)

    # --- Component: LLM quality (mean, already 0-100) ---
    llm_quality = sum(s.quality_score for s in signals) / n

    # --- Component: author credibility (mean, already 0-100) ---
    credibility = sum(s.credibility for s in signals) / n

    # --- Component: engagement (log-scaled total upvotes + comments) ---
    total_engagement = sum(s.upvotes + s.num_comments for s in signals)
    engagement = 100.0 * _log_norm(total_engagement, ceiling=20_000)

    # --- Component: mention velocity ---
    # Prefer cross-run acceleration when available; else within-run recency.
    if cross_run_velocity is not None:
        mention_velocity = max(0.0, min(100.0, cross_run_velocity))
    else:
        recency = sum(_recency_weight(s.posted_at) for s in signals)
        mention_velocity = 100.0 * _log_norm(recency * 2.0, ceiling=20)

    components = {
        "sentiment": round(sentiment, 1),
        "llm_quality": round(llm_quality, 1),
        "credibility": round(credibility, 1),
        "engagement": round(engagement, 1),
        "mention_velocity": round(mention_velocity, 1),
    }
    if technical is not None:
        components["technical"] = round(max(0.0, min(100.0, technical)), 1)
    if fundamental is not None:
        components["fundamental"] = round(max(0.0, min(100.0, fundamental)), 1)
    if news is not None:
        components["news"] = round(max(0.0, min(100.0, news)), 1)

    # Renormalize configured weights over the components actually present.
    cfg = settings.score_weights
    wsum = sum(cfg[k] for k in components) or 1.0
    weights = {k: cfg[k] / wsum for k in components}
    weighted = {k: round(components[k] * weights[k], 2) for k in components}
    master = round(sum(weighted.values()), 1)

    # --- Direction: conviction-weighted vote ---
    vote: Counter[Stance] = Counter()
    for s in signals:
        vote[s.stance] += s.conviction + 0.1
    stance = vote.most_common(1)[0][0] if vote else Stance.NEUTRAL

    confidence = round(sum(s.confidence for s in signals) / n, 3)

    return OpportunityScore(
        score=master,
        components=components,
        weighted=weighted,
        stance=stance,
        confidence=confidence,
        num_mentions=n,
    )
