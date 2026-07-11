"""Live news backend (NewsAPI-style).

Constructed only when ``NEWS_BACKEND=live``. Requires ``NEWS_API_KEY``. Uses
httpx (already a core dep). Lean is inferred with a light lexical pass; a future
phase can route this through the LLM service.
"""

from __future__ import annotations

from datetime import UTC, datetime

from app.config import settings
from app.core import get_logger
from app.core.exceptions import BackendNotAvailable, UpstreamError
from app.models.enums import Stance
from app.services.news.base import NewsBackend
from app.services.news.schemas import NewsArticle

log = get_logger(__name__)

_BULL = ("beat", "raises", "surge", "record", "upgrade", "growth", "strong", "rally")
_BEAR = ("miss", "cuts", "downgrade", "falls", "weak", "probe", "lawsuit", "slumps")


def _infer_lean(text: str) -> Stance:
    low = text.lower()
    b = sum(w in low for w in _BULL)
    s = sum(w in low for w in _BEAR)
    if b > s:
        return Stance.BULLISH
    if s > b:
        return Stance.BEARISH
    return Stance.NEUTRAL


class NewsAPIBackend(NewsBackend):
    name = "live"

    def __init__(self) -> None:
        if not settings.news_api_key:
            raise BackendNotAvailable("NEWS_BACKEND=live requires NEWS_API_KEY.")
        self._key = settings.news_api_key

    def fetch_for_ticker(  # pragma: no cover - network
        self, symbol: str, limit: int
    ) -> list[NewsArticle]:
        import httpx

        try:
            resp = httpx.get(
                "https://newsapi.org/v2/everything",
                params={
                    "q": symbol,
                    "language": "en",
                    "sortBy": "publishedAt",
                    "pageSize": limit,
                    "apiKey": self._key,
                },
                timeout=10.0,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            raise UpstreamError(f"NewsAPI failed for {symbol}: {exc}") from exc

        out: list[NewsArticle] = []
        for i, art in enumerate(data.get("articles", [])[:limit]):
            title = art.get("title") or ""
            summary = art.get("description") or ""
            published = art.get("publishedAt")
            try:
                pub = datetime.fromisoformat(published.replace("Z", "+00:00"))
            except Exception:
                pub = datetime.now(UTC)
            out.append(
                NewsArticle(
                    external_id=art.get("url") or f"{symbol}-{i}",
                    source=(art.get("source") or {}).get("name", "unknown"),
                    title=title,
                    summary=summary,
                    url=art.get("url") or "",
                    published_at=pub,
                    tickers=[symbol.upper()],
                    lean=_infer_lean(f"{title} {summary}"),
                )
            )
        return out
