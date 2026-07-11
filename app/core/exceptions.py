"""Domain exception hierarchy.

Keeping a single tree lets the API layer map errors to responses and lets
services signal intent (config vs. upstream vs. data) without leaking library
specifics.
"""

from __future__ import annotations


class AlphaPulseError(Exception):
    """Base class for all application errors."""


class ConfigurationError(AlphaPulseError):
    """A required setting is missing or invalid (e.g. live backend, no key)."""


class UpstreamError(AlphaPulseError):
    """An external provider (Reddit, LLM, market data) failed."""


class DataError(AlphaPulseError):
    """Persisted or in-flight data is malformed or inconsistent."""


class BackendNotAvailable(ConfigurationError):
    """A requested live backend cannot be constructed (missing dep or key)."""
