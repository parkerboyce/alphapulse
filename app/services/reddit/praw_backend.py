"""Live Reddit backend via PRAW.

Only constructed when ``REDDIT_BACKEND=live``. Imports PRAW lazily so the mock
path never requires the dependency. Emits the same :class:`RawPost` DTOs as the
mock backend, so the pipeline is unaffected by which one is active.
"""

from __future__ import annotations

from datetime import UTC, datetime

from app.config import settings
from app.core import get_logger
from app.core.exceptions import BackendNotAvailable, UpstreamError
from app.services.reddit.base import RedditBackend
from app.services.reddit.schemas import RawAuthor, RawComment, RawPost

log = get_logger(__name__)


class PrawRedditBackend(RedditBackend):
    """Reddit's official API through PRAW."""

    name = "live"

    def __init__(self) -> None:
        if not (settings.reddit_client_id and settings.reddit_client_secret):
            raise BackendNotAvailable(
                "REDDIT_BACKEND=live requires REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET."
            )
        try:
            import praw
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise BackendNotAvailable(
                "praw is not installed. Install with: pip install 'alphapulse[reddit]'"
            ) from exc

        self._client = praw.Reddit(
            client_id=settings.reddit_client_id,
            client_secret=settings.reddit_client_secret,
            user_agent=settings.reddit_user_agent,
            check_for_async=False,
        )
        self._client.read_only = True

    def fetch_new(self, subreddit: str, limit: int) -> list[RawPost]:
        try:
            submissions = self._client.subreddit(subreddit).new(limit=limit)
            return [self._to_raw(s) for s in submissions]
        except Exception as exc:  # pragma: no cover - network path
            raise UpstreamError(f"Reddit fetch failed for r/{subreddit}: {exc}") from exc

    def _to_raw(self, s: object) -> RawPost:  # pragma: no cover - network path
        author = getattr(s, "author", None)
        username = getattr(author, "name", "[deleted]") if author else "[deleted]"
        created = datetime.fromtimestamp(getattr(s, "created_utc", 0), tz=UTC)

        acct_age = 0
        karma = 0
        if author is not None:
            try:
                acct_created = datetime.fromtimestamp(author.created_utc, tz=UTC)
                acct_age = (datetime.now(UTC) - acct_created).days
                karma = int(getattr(author, "link_karma", 0)) + int(
                    getattr(author, "comment_karma", 0)
                )
            except Exception:
                pass

        comments: list[RawComment] = []
        try:
            s.comments.replace_more(limit=0)
            for c in list(s.comments)[:5]:
                c_author = getattr(c.author, "name", "[deleted]") if c.author else "[deleted]"
                comments.append(
                    RawComment(
                        reddit_id=c.id,
                        author=c_author,
                        body=c.body or "",
                        upvotes=int(c.score),
                        posted_at=datetime.fromtimestamp(c.created_utc, tz=UTC),
                    )
                )
        except Exception:
            pass

        return RawPost(
            reddit_id=s.id,
            subreddit=subreddit_of(s),
            title=s.title or "",
            body=getattr(s, "selftext", "") or "",
            url=f"https://reddit.com{getattr(s, 'permalink', '')}",
            author=RawAuthor(username=username, account_age_days=acct_age, karma=karma),
            upvotes=int(getattr(s, "score", 0)),
            upvote_ratio=float(getattr(s, "upvote_ratio", 0.0)),
            num_comments=int(getattr(s, "num_comments", 0)),
            awards=int(getattr(s, "total_awards_received", 0)),
            posted_at=created,
            comments=comments,
        )


def subreddit_of(submission: object) -> str:  # pragma: no cover - trivial
    sub = getattr(submission, "subreddit", None)
    return str(getattr(sub, "display_name", sub) or "")
