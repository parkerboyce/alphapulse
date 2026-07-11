"""FastAPI application factory."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import __version__
from app.api.routes import (
    backtest,
    health,
    market,
    ml,
    news,
    opportunities,
    paper,
    runs,
    themes,
    tickers,
)
from app.core import configure_logging, get_logger
from app.database import init_db

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    init_db()  # idempotent; Alembic owns prod migrations
    log.info("api.startup", version=__version__)
    yield
    log.info("api.shutdown")


def create_app() -> FastAPI:
    app = FastAPI(
        title="AlphaPulse API",
        version=__version__,
        description="AI-powered alternative-data investment research platform.",
        lifespan=lifespan,
    )
    app.include_router(health.router)
    app.include_router(opportunities.router)
    app.include_router(runs.router)
    app.include_router(themes.router)
    app.include_router(tickers.router)
    app.include_router(market.router)
    app.include_router(news.router)
    app.include_router(ml.router)
    app.include_router(backtest.router)
    app.include_router(paper.router)

    @app.get("/", tags=["system"])
    def root() -> dict[str, str]:
        return {"name": "AlphaPulse", "version": __version__, "docs": "/docs"}

    return app


app = create_app()
