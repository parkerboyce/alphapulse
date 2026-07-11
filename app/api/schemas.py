"""API response models (serialization contract)."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    version: str
    env: str
    backends: dict[str, str]
    db_ok: bool


class OpportunityOut(BaseModel):
    id: int
    ticker: str
    asset_type: str
    score: float
    stance: str
    confidence: float
    summary: str
    catalysts: list[str]
    risks: list[str]
    themes: list[str]
    num_mentions: int
    components: dict[str, float]
    raw_components: dict[str, float]
    supporting_post_ids: list[int]
    # Market context (Phase 3)
    technical_score: float | None = None
    fundamental_score: float | None = None
    sector: str | None = None
    price: float | None = None
    entry: float | None = None
    stop_loss: float | None = None
    target_price: float | None = None
    market: dict = {}
    # News corroboration (Phase 4)
    news_score: float | None = None
    news_count: int = 0
    news_corroborates: bool = False
    shared_catalysts: list[str] = []
    supporting_news: list[dict] = []
    # ML return predictions (Phase 5)
    ml_prediction: dict[str, float] = {}


class RunOut(BaseModel):
    id: int
    status: str
    started_at: datetime
    finished_at: datetime | None
    posts_collected: int
    posts_kept: int
    tickers_found: int
    analyses_created: int
    opportunities_created: int
    duplicate_clusters: int
    themes_detected: int
    emerging_themes: int
    news_articles: int


class RunTriggerResponse(BaseModel):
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


class ThemeOut(BaseModel):
    label: str
    size: int
    prev_size: int
    velocity: float
    is_emerging: bool
    avg_sentiment: float
    top_terms: list[str]
    tickers: list[str]
    example_post_ids: list[int]


class MLMetricOut(BaseModel):
    model_name: str
    horizon: int
    n_samples: int
    n_features: int
    direction_accuracy: float
    metrics: dict[str, float]
    feature_importance: dict[str, float]
    trained_at: datetime


class MLTrainResponse(BaseModel):
    model_name: str
    horizons: list[int]
    n_samples: int
    reports: list[dict]


class BacktestSummaryOut(BaseModel):
    id: int
    signal: str
    direction: str
    top_n: int
    sharpe: float
    n_trades: int
    metrics: dict[str, float]
    created_at: datetime


class PaperPositionOut(BaseModel):
    symbol: str
    shares: float
    avg_price: float
    price: float
    market_value: float
    unrealized_pnl: float


class PaperTradeOut(BaseModel):
    symbol: str
    side: str
    shares: float
    price: float
    value: float
    realized_pnl: float
    at: datetime


class PaperEquityOut(BaseModel):
    equity: float
    cash: float
    positions_value: float
    at: datetime


class PaperStateOut(BaseModel):
    name: str
    starting_cash: float
    cash: float
    equity: float
    total_return: float
    positions: list[PaperPositionOut]
    recent_trades: list[PaperTradeOut]
    equity_curve: list[PaperEquityOut]


class NewsOut(BaseModel):
    source: str
    title: str
    summary: str
    url: str
    published_at: datetime
    lean: str
    tickers: list[str]


class TickerStatOut(BaseModel):
    run_id: int
    symbol: str
    mentions: int
    prev_mentions: int
    delta: int
    velocity: float
    velocity_score: float
    unique_authors: int
    avg_sentiment: float
    avg_quality: float
    avg_credibility: float
