"""String-valued enums shared across models and services.

Stored as plain strings in the DB for portability (SQLite ↔ Postgres) and easy
JSON serialization at the API boundary.
"""

from __future__ import annotations

from enum import StrEnum


class AssetType(StrEnum):
    EQUITY = "equity"
    CRYPTO = "crypto"
    ETF = "etf"
    UNKNOWN = "unknown"


class Stance(StrEnum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"


class ContentType(StrEnum):
    NEWS = "news"
    DUE_DILIGENCE = "due_diligence"
    MEME = "meme"
    QUESTION = "question"
    TECHNICAL_ANALYSIS = "technical_analysis"
    FUNDAMENTAL_ANALYSIS = "fundamental_analysis"
    MACRO = "macro"
    UNKNOWN = "unknown"


class MentionSource(StrEnum):
    REGEX = "regex"
    LLM = "llm"


class RunStatus(StrEnum):
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
