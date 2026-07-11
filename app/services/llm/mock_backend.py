"""Deterministic mock LLM backend.

Derives a *plausible* structured analysis from the post text using lexical
heuristics. It is intentionally rule-based so the pipeline, scoring, and tests
are fully reproducible without any API. Swap ``LLM_BACKEND=live`` for real
model calls with identical output shape.
"""

from __future__ import annotations

import re

from app.models.enums import Stance
from app.services.llm.base import LLMBackend
from app.services.llm.schemas import LLMAnalysis, SentimentBreakdown
from app.services.reddit.schemas import RawPost
from app.services.reddit.ticker_extraction import extract_tickers

_BULL = (
    "long",
    "buy",
    "breakout",
    "ripping",
    "moon",
    "undervalued",
    "growth",
    "beat",
    "bullish",
    "calls",
    "compounding",
    "tailwind",
    "upside",
    "rip",
)
_BEAR = (
    "short",
    "sell",
    "overvalued",
    "dump",
    "puts",
    "bearish",
    "risk",
    "dead money",
    "trimmed",
    "downside",
    "crash",
    "bubble",
    "shock",
)

_THEME_MAP = {
    "ai": "AI",
    "datacenter": "AI",
    "data center": "AI",
    "gpu": "AI",
    "blackwell": "AI",
    "neocloud": "AI",
    "bitcoin": "Bitcoin_Treasury",
    "btc": "Bitcoin",
    "eth": "Ethereum",
    "crypto": "Crypto",
    "staking": "Ethereum",
    "defense": "Defense",
    "geopolitic": "Defense",
    "rate cut": "Rate_Cuts",
    "fed": "Macro",
    "inflation": "Macro",
    "semiconductor": "Semiconductors",
    "chip": "Semiconductors",
    "dividend": "Dividends",
    "small cap": "Small_Caps",
}
_INDUSTRY_MAP = {
    "nvda": "Semiconductors",
    "amd": "Semiconductors",
    "smci": "Hardware",
    "mstr": "Crypto/Software",
    "coin": "Crypto",
    "lmt": "Defense",
    "rtx": "Defense",
    "aapl": "Consumer Tech",
    "msft": "Software",
    "iwm": "Small Caps",
    "eth": "Crypto",
    "btc": "Crypto",
}
_MEME = ("🚀", "💎", "🙌", "yolo", "wife's boyfriend", "tendies")
_SENTENCE = re.compile(r"[^.!?\n]+[.!?]?")


class MockLLMBackend(LLMBackend):
    name = "mock"

    def analyze_post(self, post: RawPost, seed_tickers: list[str]) -> LLMAnalysis:
        text = f"{post.title} {post.body}"
        low = text.lower()

        bull = sum(low.count(w) for w in _BULL)
        bear = sum(low.count(w) for w in _BEAR)
        total = bull + bear

        if total == 0:
            stance, b_score, be_score = Stance.NEUTRAL, 0.2, 0.2
        elif bull >= bear:
            stance = Stance.BULLISH
            b_score, be_score = bull / total, bear / total
        else:
            stance = Stance.BEARISH
            b_score, be_score = bull / total, bear / total

        neutral = max(0.0, 1.0 - (b_score + be_score))
        conviction = min(1.0, total / 8.0)
        is_meme = any(m in low for m in _MEME)
        urgency = min(1.0, (post.body.count("!") + (2 if is_meme else 0)) / 5.0)

        tickers = sorted(set(seed_tickers) | extract_tickers(text))
        themes = sorted({v for k, v in _THEME_MAP.items() if k in low})
        industries = sorted(
            {_INDUSTRY_MAP[t.lower()] for t in tickers if t.lower() in _INDUSTRY_MAP}
        )

        catalysts = self._extract(text, (*_BULL, "guidance", "demand", "backlog", "cuts"))
        risks = self._extract(text, ("risk", "shock", "sticky", "dump", "pause", "downside"))

        quality = self._quality(post, is_meme, len(catalysts), len(risks), conviction)
        confidence = round(min(0.95, 0.3 + 0.5 * conviction + (0.15 if not is_meme else -0.1)), 3)

        return LLMAnalysis(
            summary=self._summary(post, stance),
            stance=stance,
            confidence=max(0.05, confidence),
            sentiment=SentimentBreakdown(
                bullish=round(b_score, 3),
                bearish=round(be_score, 3),
                neutral=round(neutral, 3),
                conviction=round(conviction, 3),
                urgency=round(urgency, 3),
                emotion="hype" if is_meme else ("confident" if conviction > 0.5 else "measured"),
            ),
            horizon=self._horizon(low),
            tickers=tickers,
            catalysts=catalysts[:4],
            risks=risks[:4],
            industries=industries,
            themes=themes,
            key_metrics=self._metrics(text),
            reasoning=(
                f"Lexical stance={stance.value} ({bull} bull / {bear} bear cues); "
                f"conviction {conviction:.2f}. Corroborate with price/volume before acting."
            ),
            quality_score=quality,
            model_name="mock",
        )

    @staticmethod
    def _summary(post: RawPost, stance: Stance) -> str:
        head = post.title.strip().rstrip(".")
        return f"{head} — net {stance.value} read."

    @staticmethod
    def _extract(text: str, terms: tuple[str, ...]) -> list[str]:
        out: list[str] = []
        for sent in _SENTENCE.findall(text):
            s = sent.strip()
            if s and any(t in s.lower() for t in terms):
                out.append(s if len(s) <= 160 else s[:157] + "...")
        # de-dup preserving order
        seen: set[str] = set()
        uniq = []
        for s in out:
            if s.lower() not in seen:
                seen.add(s.lower())
                uniq.append(s)
        return uniq

    @staticmethod
    def _horizon(low: str) -> str:
        if any(w in low for w in ("weeklies", "today", "breakout", "eod")):
            return "days"
        if any(w in low for w in ("quarter", "guidance", "next year")):
            return "months"
        if any(w in low for w in ("long term", "compounding", "hold", "treasury")):
            return "long_term"
        return "weeks"

    @staticmethod
    def _metrics(text: str) -> dict[str, str]:
        metrics: dict[str, str] = {}
        for m in re.finditer(r"(\d+(?:\.\d+)?)\s*%", text):
            metrics.setdefault("mentioned_pct", m.group(0))
        if "margin" in text.lower():
            metrics["theme"] = "margins"
        return metrics

    @staticmethod
    def _quality(
        post: RawPost, is_meme: bool, n_catalysts: int, n_risks: int, conviction: float
    ) -> float:
        score = 40.0
        score += min(20.0, len(post.body) / 25.0)  # substance
        score += 8.0 * min(2, n_catalysts)
        score += 6.0 * min(2, n_risks)  # acknowledging risk = higher quality
        score += 15.0 * conviction
        if is_meme:
            score -= 35.0
        if post.upvote_ratio >= 0.9:
            score += 5.0
        return round(max(0.0, min(100.0, score)), 1)
