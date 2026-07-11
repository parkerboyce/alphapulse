"""Prompt construction for LLM post analysis.

Kept in one place so the mock backend, live backends, and future evals all share
the exact same instructions and JSON contract.
"""

from __future__ import annotations

import json

from app.services.reddit.schemas import RawPost

SYSTEM_PROMPT = """You are a senior buy-side analyst at a quantitative hedge fund.
You read retail/investor social posts as ALTERNATIVE DATA — a weak, noisy signal
to be corroborated, never a sole basis for a trade. Be skeptical of hype.

For each post, produce a rigorous, structured read: the thesis, directional
stance, your confidence, concrete catalysts and risks, the likely time horizon,
relevant industries/themes, and any quantifiable metrics mentioned. Also rate
the POST QUALITY (0-100): reward specific, evidenced, falsifiable analysis;
penalize vague hype, memes, and pump language.

Return ONLY valid JSON matching the provided schema. No prose outside JSON."""

_SCHEMA_HINT = {
    "summary": "one-sentence thesis",
    "stance": "bullish | bearish | neutral",
    "confidence": "0.0-1.0",
    "sentiment": {
        "bullish": "0-1",
        "bearish": "0-1",
        "neutral": "0-1",
        "conviction": "0-1",
        "urgency": "0-1",
        "emotion": "word",
    },
    "horizon": "days | weeks | months | long_term | unknown",
    "tickers": ["UPPERCASE symbols discussed"],
    "catalysts": ["concrete near-term drivers"],
    "risks": ["concrete downside risks"],
    "industries": ["e.g. semiconductors"],
    "themes": ["e.g. AI, rate_cuts"],
    "key_metrics": {"metric": "value as string"},
    "reasoning": "2-3 sentences on why",
    "quality_score": "0-100",
}


def build_user_prompt(post: RawPost, seed_tickers: list[str]) -> str:
    """Render the per-post user message."""
    return (
        f"SUBREDDIT: r/{post.subreddit}\n"
        f"TITLE: {post.title}\n"
        f"BODY:\n{post.body or '(no body)'}\n\n"
        f"UPVOTES: {post.upvotes} | RATIO: {post.upvote_ratio} | "
        f"COMMENTS: {post.num_comments}\n"
        f"REGEX_TICKERS: {', '.join(seed_tickers) or '(none)'}\n\n"
        "Return JSON with exactly these fields:\n"
        f"{json.dumps(_SCHEMA_HINT, indent=2)}"
    )
