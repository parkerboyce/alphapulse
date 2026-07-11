"""Live LLM backends (Anthropic / OpenAI).

Constructed only when ``LLM_BACKEND=live``. SDKs are imported lazily so the mock
path needs neither installed. Both coerce the model's JSON into
:class:`LLMAnalysis`, retrying on transient/parse errors.
"""

from __future__ import annotations

import json

from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import settings
from app.core import get_logger
from app.core.exceptions import BackendNotAvailable, UpstreamError
from app.services.llm.base import LLMBackend
from app.services.llm.prompts import SYSTEM_PROMPT, build_user_prompt
from app.services.llm.schemas import LLMAnalysis
from app.services.reddit.schemas import RawPost

log = get_logger(__name__)


def _coerce(raw_text: str, model_name: str) -> LLMAnalysis:
    """Parse a model response (possibly fenced) into LLMAnalysis."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.split("\n", 1)[1] if "\n" in text else text
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise UpstreamError("LLM did not return JSON")
    data = json.loads(text[start : end + 1])
    data["model_name"] = model_name
    return LLMAnalysis.model_validate(data)


class AnthropicLLMBackend(LLMBackend):
    name = "live:anthropic"

    def __init__(self) -> None:
        if not settings.anthropic_api_key:
            raise BackendNotAvailable("LLM_BACKEND=live requires ANTHROPIC_API_KEY.")
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - optional extra
            raise BackendNotAvailable(
                "anthropic not installed. Install with: pip install 'alphapulse[llm]'"
            ) from exc
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        self._model = settings.anthropic_model

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8), reraise=True)
    def analyze_post(  # pragma: no cover - network
        self, post: RawPost, seed_tickers: list[str]
    ) -> LLMAnalysis:
        # Note: Anthropic Messages API — no temperature param per house style.
        resp = self._client.messages.create(
            model=self._model,
            max_tokens=1500,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": build_user_prompt(post, seed_tickers)}],
        )
        text = "".join(block.text for block in resp.content if block.type == "text")
        return _coerce(text, self._model)


class OpenAILLMBackend(LLMBackend):
    name = "live:openai"

    def __init__(self) -> None:
        if not settings.openai_api_key:
            raise BackendNotAvailable("LLM_BACKEND=live requires OPENAI_API_KEY.")
        try:
            import openai
        except ImportError as exc:  # pragma: no cover - optional extra
            raise BackendNotAvailable(
                "openai not installed. Install with: pip install 'alphapulse[llm]'"
            ) from exc
        self._client = openai.OpenAI(api_key=settings.openai_api_key)
        self._model = settings.openai_model

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8), reraise=True)
    def analyze_post(  # pragma: no cover - network
        self, post: RawPost, seed_tickers: list[str]
    ) -> LLMAnalysis:
        resp = self._client.chat.completions.create(
            model=self._model,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(post, seed_tickers)},
            ],
        )
        return _coerce(resp.choices[0].message.content or "", self._model)
