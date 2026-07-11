"""Author credibility model → 0-100 score.

Explainable, weighted blend of account maturity, karma, and typical engagement,
penalized by spam signals. Prediction-accuracy tracking is a future input
(recorded in the schema, wired in a later phase).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from app.services.reddit.filters import is_bot
from app.services.reddit.schemas import RawAuthor


@dataclass(frozen=True)
class CredibilityResult:
    score: float  # 0-100
    spam_probability: float  # 0-1
    is_bot: bool
    components: dict[str, float]


def _log_scale(value: float, ceiling: float) -> float:
    """Map a non-negative value onto [0, 1] with diminishing returns."""
    if value <= 0:
        return 0.0
    return min(1.0, math.log1p(value) / math.log1p(ceiling))


def score_author(author: RawAuthor) -> CredibilityResult:
    """Compute a credibility profile for an author."""
    age = _log_scale(author.account_age_days, ceiling=3650)  # ~10y saturates
    karma = _log_scale(author.karma, ceiling=500_000)
    engagement = _log_scale(author.avg_upvotes, ceiling=500)

    components = {
        "account_age": round(age, 3),
        "karma": round(karma, 3),
        "engagement": round(engagement, 3),
    }
    base = 0.45 * age + 0.35 * karma + 0.20 * engagement

    bot = is_bot(author)
    spam_prob = 0.0
    if bot:
        spam_prob = 0.8
        base *= 0.3  # heavy penalty
    elif author.account_age_days < 30 and author.karma < 100:
        spam_prob = 0.4
        base *= 0.7

    return CredibilityResult(
        score=round(100 * base, 1),
        spam_probability=round(spam_prob, 3),
        is_bot=bot,
        components=components,
    )
