"""Reddit↔news corroboration.

Compares a ticker's news flow against its Reddit-derived stance and catalysts.
Agreement (news leaning the same way, discussing the same catalysts) raises a
corroboration score and boosts opportunity confidence; conflicting news reduces
it. This is how AlphaPulse cross-checks the alt-data signal against reported news
— Reddit is never trusted alone.
"""

from __future__ import annotations

from app.config import settings
from app.models.enums import Stance
from app.services.embeddings.text_utils import tokenize
from app.services.news.schemas import Corroboration, NewsArticle

_OPPOSITE = {Stance.BULLISH: Stance.BEARISH, Stance.BEARISH: Stance.BULLISH}


def _shared_catalysts(reddit_catalysts: list[str], articles: list[NewsArticle]) -> list[str]:
    reddit_terms = {t for c in reddit_catalysts for t in tokenize(c) if len(t) > 3}
    if not reddit_terms:
        return []
    news_terms = {t for a in articles for t in tokenize(f"{a.title} {a.summary}")}
    shared = sorted(reddit_terms & news_terms)
    return shared[:6]


def corroborate(
    symbol: str,
    stance: Stance,
    reddit_catalysts: list[str],
    articles: list[NewsArticle],
) -> Corroboration:
    """Score how strongly recent news corroborates the Reddit thesis."""
    n = len(articles)
    if n == 0:
        return Corroboration(symbol=symbol.upper())

    agreeing = sum(1 for a in articles if a.lean == stance and stance != Stance.NEUTRAL)
    opposite = _OPPOSITE.get(stance)
    conflicting = sum(1 for a in articles if opposite is not None and a.lean == opposite)

    shared = _shared_catalysts(reddit_catalysts, articles)

    agree_ratio = agreeing / n
    conflict_ratio = conflicting / n
    volume_norm = min(1.0, n / 5.0)
    catalyst_overlap = min(1.0, len(shared) / 3.0)

    score = 100.0 * (0.5 * agree_ratio + 0.3 * volume_norm + 0.2 * catalyst_overlap)
    corroborates = n >= 1 and agree_ratio >= 0.5 and agreeing > conflicting

    boost_max = settings.news_confidence_boost_max
    confidence_boost = max(-boost_max, min(boost_max, boost_max * (agree_ratio - conflict_ratio)))

    return Corroboration(
        symbol=symbol.upper(),
        news_count=n,
        agreeing=agreeing,
        conflicting=conflicting,
        shared_catalysts=shared,
        score=round(score, 1),
        corroborates=corroborates,
        confidence_boost=round(confidence_boost, 3),
        articles=articles,
    )
