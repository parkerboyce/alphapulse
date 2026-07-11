"""Heuristic content-type classifier.

Cheap keyword/shape rules that run before the (expensive) LLM pass so the
pipeline can prioritize substantive posts (DD, news, analysis) and de-prioritize
memes/questions. The LLM can override in its structured output.
"""

from __future__ import annotations

from app.models.enums import ContentType
from app.services.reddit.schemas import RawPost

_TA_TERMS = (
    "rsi",
    "macd",
    "moving average",
    "cup and handle",
    "breakout",
    "support",
    "resistance",
    "200day",
    "200 day",
    "fibonacci",
    "trendline",
)
_FA_TERMS = (
    "valuation",
    "p/e",
    "pe ratio",
    "eps",
    "free cash flow",
    "fcf",
    "margins",
    "revenue growth",
    "balance sheet",
    "roic",
    "ev/ebitda",
)
_MACRO_TERMS = (
    "fed",
    "rate cut",
    "inflation",
    "cpi",
    "gdp",
    "tariff",
    "yield curve",
    "recession",
    "soft landing",
    "fomc",
)
_NEWS_TERMS = (
    "announced",
    "reports",
    "reuters",
    "bloomberg",
    "breaking",
    "earnings beat",
    "guidance",
    "sec filing",
    "press release",
)
_MEME_TERMS = (
    "yolo",
    "🚀",
    "💎",
    "🙌",
    "moon",
    "tendies",
    "wife's boyfriend",
    "diamond hands",
    "ape",
)


def _count(text: str, terms: tuple[str, ...]) -> int:
    return sum(1 for t in terms if t in text)


def classify_content(post: RawPost) -> ContentType:
    """Assign a coarse content type from title + body."""
    text = f"{post.title} {post.body}".lower()

    # Questions can still be analytical; only treat as a question if not DD-heavy.
    is_question = post.title.strip().endswith("?") or text.startswith("question")
    if is_question and _count(text, _FA_TERMS) + _count(text, _TA_TERMS) < 2:
        return ContentType.QUESTION

    scores = {
        ContentType.MEME: _count(text, _MEME_TERMS) * 1.2,
        ContentType.TECHNICAL_ANALYSIS: _count(text, _TA_TERMS),
        ContentType.FUNDAMENTAL_ANALYSIS: _count(text, _FA_TERMS),
        ContentType.MACRO: _count(text, _MACRO_TERMS),
        ContentType.NEWS: _count(text, _NEWS_TERMS),
    }
    best = max(scores, key=lambda k: scores[k])
    if scores[best] == 0:
        # Substantial prose with no meme markers → treat as due diligence.
        return ContentType.DUE_DILIGENCE if len(post.body) > 240 else ContentType.UNKNOWN
    return best
