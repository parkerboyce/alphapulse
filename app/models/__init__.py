"""ORM models. Importing this package registers all mappers."""

from app.models.analysis import Analysis
from app.models.backtest import BacktestRun
from app.models.enums import (
    AssetType,
    ContentType,
    MentionSource,
    RunStatus,
    Stance,
)
from app.models.market import Mention, Ticker
from app.models.metrics import ThemeSnapshot, TickerStat
from app.models.ml import MLTrainingRun
from app.models.news import NewsArticle
from app.models.opportunity import Opportunity, PipelineRun
from app.models.paper import (
    PaperAccount,
    PaperEquityPoint,
    PaperPosition,
    PaperTrade,
)
from app.models.reddit import Author, RedditComment, RedditPost

__all__ = [
    "Analysis",
    "AssetType",
    "Author",
    "BacktestRun",
    "ContentType",
    "MLTrainingRun",
    "Mention",
    "MentionSource",
    "NewsArticle",
    "Opportunity",
    "PaperAccount",
    "PaperEquityPoint",
    "PaperPosition",
    "PaperTrade",
    "PipelineRun",
    "RedditComment",
    "RedditPost",
    "RunStatus",
    "Stance",
    "ThemeSnapshot",
    "Ticker",
    "TickerStat",
]
