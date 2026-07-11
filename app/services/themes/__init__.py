"""Emerging-theme detection service."""

from app.services.themes.detector import (
    DetectedTheme,
    ThemeDoc,
    detect_and_store_themes,
)

__all__ = ["DetectedTheme", "ThemeDoc", "detect_and_store_themes"]
