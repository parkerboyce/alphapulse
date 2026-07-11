"""Structured LLM output contract.

Both the mock and live backends must return an :class:`LLMAnalysis`. The live
backends coerce the model's JSON into this schema (with retries on mismatch);
the pipeline persists it into the :class:`~app.models.analysis.Analysis` row.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from app.models.enums import Stance


class SentimentBreakdown(BaseModel):
    bullish: float = Field(0.0, ge=0.0, le=1.0)
    bearish: float = Field(0.0, ge=0.0, le=1.0)
    neutral: float = Field(0.0, ge=0.0, le=1.0)
    conviction: float = Field(0.0, ge=0.0, le=1.0)
    urgency: float = Field(0.0, ge=0.0, le=1.0)
    emotion: str = "neutral"


class LLMAnalysis(BaseModel):
    """The LLM's structured read of a single post."""

    summary: str = ""
    stance: Stance = Stance.NEUTRAL
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    sentiment: SentimentBreakdown = Field(default_factory=SentimentBreakdown)
    horizon: str = "unknown"  # e.g. days, weeks, months, long_term
    tickers: list[str] = Field(default_factory=list)  # LLM-surfaced tickers
    catalysts: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    industries: list[str] = Field(default_factory=list)
    themes: list[str] = Field(default_factory=list)
    key_metrics: dict[str, str] = Field(default_factory=dict)
    reasoning: str = ""
    quality_score: float = Field(0.0, ge=0.0, le=100.0)
    model_name: str = "mock"

    @field_validator("tickers", "industries", "themes", "catalysts", "risks")
    @classmethod
    def _dedupe(cls, v: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for item in v:
            key = item.strip()
            if key and key.lower() not in seen:
                seen.add(key.lower())
                out.append(key)
        return out
