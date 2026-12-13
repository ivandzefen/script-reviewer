"""Language validation and isolation utilities."""

from __future__ import annotations

from script_reviewer.exceptions import UnsupportedLanguageError

SUPPORTED_LOCALES: frozenset[str] = frozenset({"en"})


def validate_language(locale: str) -> str:
    """Normalize a BCP-47 locale tag and enforce English-only v1 support."""
    normalized = locale.strip().lower().replace("_", "-")
    primary = normalized.split("-", maxsplit=1)[0]
    if primary not in SUPPORTED_LOCALES:
        raise UnsupportedLanguageError(
            f"Unsupported language '{locale}'. Supported v1 locales: {sorted(SUPPORTED_LOCALES)}"
        )
    return primary
