"""Central, fully-typed application configuration.

All settings are sourced from environment variables / `.env` and validated
by pydantic. Import the singleton via ``from app.config import settings``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Backend = Literal["mock", "live"]


class Settings(BaseSettings):
    """Typed view over the environment.

    Nothing here should require a network call or secret to construct — the
    defaults must yield a fully-runnable *mock* system.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- General ---
    app_env: Literal["development", "production"] = "development"
    log_level: str = "INFO"
    log_json: bool = False

    # --- Database ---
    database_url: str = "sqlite:///./data/alphapulse.db"

    # --- Redis / Celery ---
    redis_url: str = "redis://localhost:6379/0"

    # --- Backend selection ---
    reddit_backend: Backend = "mock"
    llm_backend: Backend = "mock"
    market_backend: Backend = "mock"
    embedding_backend: Backend = "mock"
    news_backend: Backend = "mock"

    # --- Reddit ---
    reddit_client_id: str = ""
    reddit_client_secret: str = ""
    reddit_user_agent: str = "alphapulse/0.1"
    # Equities-only universe: stock-focused subreddits (no crypto/ETF feeds).
    reddit_subreddits: str = (
        "stocks,investing,wallstreetbets,options,valueinvesting,"
        "StockMarket,SecurityAnalysis,dividends"
    )

    # --- LLM ---
    llm_provider: Literal["anthropic", "openai"] = "anthropic"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-opus-4-8"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o"

    # --- Scoring weights ---
    # Reddit/alt-data components (Phases 1-2)
    score_weight_sentiment: float = 0.22
    score_weight_llm_quality: float = 0.14
    score_weight_credibility: float = 0.10
    score_weight_engagement: float = 0.10
    score_weight_mention_velocity: float = 0.14
    # Market components (Phase 3) — Reddit is never the sole signal.
    score_weight_technical: float = 0.18
    score_weight_fundamental: float = 0.12
    # News corroboration (Phase 4)
    score_weight_news: float = 0.10

    # --- Pipeline ---
    pipeline_post_limit: int = 50
    opportunity_min_score: float = 55.0

    # --- Embeddings (Phase 2) ---
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dim: int = 256  # dimension of the deterministic mock embedder

    # --- Clustering / themes (Phase 2) ---
    cluster_similarity_threshold: float = 0.82  # duplicate-post cosine cutoff
    theme_similarity_threshold: float = 0.62  # theme-cluster cosine cutoff
    theme_min_cluster_size: int = 3
    emerging_theme_growth: float = 1.5  # velocity ratio to flag a theme "emerging"

    # --- Celery / scheduling (Phase 2) ---
    celery_eager: bool = True  # run tasks inline (no broker) — dev/test default
    celery_beat_interval_seconds: int = 300  # periodic pipeline cadence

    # --- Market data (Phase 3) ---
    market_history_days: int = 200  # OHLCV lookback for indicators
    atr_stop_multiplier: float = 2.0  # stop distance = k * ATR
    atr_target_multiplier: float = 3.0  # target distance = m * ATR

    # --- News (Phase 4) ---
    news_api_key: str = ""
    news_per_ticker: int = 5  # articles pulled per ticker per run
    news_confidence_boost_max: float = 0.15  # max uplift to opportunity confidence

    # --- Machine learning (Phase 5) ---
    # ridge (default, dep-free) | logistic | random_forest | gradient_boosting | xgboost | lightgbm
    ml_model: str = "ridge"
    ml_horizons: str = "1,5,20,60"  # forward-return horizons (days) to model
    ml_history_days: int = 500  # OHLCV history used to build the training set
    ml_ridge_alpha: float = 1.0  # L2 strength for the default numpy model

    # --- Backtesting (Phase 6) ---
    backtest_history_days: int = 500
    backtest_top_n: int = 10
    backtest_holding_days: int = 10  # rebalance frequency
    backtest_lookback: int = 20  # momentum signal lookback
    backtest_benchmark: str = "SPY"

    # --- Paper trading (Phase 6) ---
    paper_starting_cash: float = 100_000.0
    paper_top_n: int = 10  # positions held by the paper account

    @field_validator("log_level")
    @classmethod
    def _upper_level(cls, v: str) -> str:
        return v.upper()

    @property
    def subreddit_list(self) -> list[str]:
        """Configured subreddits as a clean list."""
        return [s.strip() for s in self.reddit_subreddits.split(",") if s.strip()]

    @property
    def ml_horizon_list(self) -> list[int]:
        """Configured ML forward-return horizons as ints."""
        return [int(h.strip()) for h in self.ml_horizons.split(",") if h.strip()]

    @property
    def score_weights(self) -> dict[str, float]:
        """Normalized weights for ALL scoring components (sum to 1.0).

        The scorer renormalizes over whichever components are actually present
        for a given ticker, so a missing market signal (e.g. an untradable
        symbol) simply reallocates weight across the available components.
        """
        raw = {
            "sentiment": self.score_weight_sentiment,
            "llm_quality": self.score_weight_llm_quality,
            "credibility": self.score_weight_credibility,
            "engagement": self.score_weight_engagement,
            "mention_velocity": self.score_weight_mention_velocity,
            "technical": self.score_weight_technical,
            "fundamental": self.score_weight_fundamental,
            "news": self.score_weight_news,
        }
        total = sum(raw.values()) or 1.0
        return {k: v / total for k, v in raw.items()}


@lru_cache
def get_settings() -> Settings:
    """Return the cached settings singleton."""
    return Settings()


settings = get_settings()
