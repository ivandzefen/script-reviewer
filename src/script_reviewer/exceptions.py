"""Typed exception hierarchy for script-reviewer."""

from __future__ import annotations


class ScriptReviewerError(Exception):
    """Base exception for all script-reviewer errors."""


class UnsupportedLanguageError(ScriptReviewerError):
    """Raised when a script requests a locale not supported by this version."""


class ProviderConfigurationError(ScriptReviewerError):
    """Raised when an LLM provider is misconfigured or missing required extras."""
