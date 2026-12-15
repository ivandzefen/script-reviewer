"""LLM provider configuration resolution and lazy factory."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from urllib.parse import urlparse

from pydantic import SecretStr

from script_reviewer.exceptions import ProviderConfigurationError
from script_reviewer.models import LLMConfig, ProviderName, StructuredOutputMode
from script_reviewer.protocols import LLMProvider

logger = logging.getLogger("script_reviewer.providers")

DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-haiku-4-5",
    "google": "gemini-2.5-flash",
}

_VENDOR_ENV_ORDER: tuple[tuple[ProviderName, str], ...] = (
    ("openai", "OPENAI_API_KEY"),
    ("anthropic", "ANTHROPIC_API_KEY"),
    ("google", "GEMINI_API_KEY"),
)

_PROVIDER_EXTRA_HINT: dict[ProviderName, str] = {
    "openai": "openai",
    "openai_compatible": "openai",
    "anthropic": "anthropic",
    "google": "google",
}


def _check_base_url_tls(base_url: str, warnings: list[str] | None = None) -> None:
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    is_local = host in {"localhost", "127.0.0.1", "::1"}
    if parsed.scheme == "http" and not is_local:
        msg = f"Using non-TLS base_url '{base_url}' for non-localhost openai_compatible endpoint."
        logger.warning(msg)
        if warnings is not None:
            warnings.append(msg)


def resolve_llm_config(
    *,
    provider: ProviderName | None = None,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    structured_output_mode: StructuredOutputMode = "auto",
    timeout_seconds: float = 45.0,
    max_retries: int = 2,
    max_tokens: int = 2048,
    temperature: float | None = 0.0,
    env: Mapping[str, str] | None = None,
    warnings: list[str] | None = None,
) -> LLMConfig | None:
    """Resolve LLMConfig with precedence: explicit kwargs > SCRIPT_REVIEWER_* > vendor env vars.

    Returns None when no provider and no API key are configured (graceful llm_unconfigured mode).
    Raises ProviderConfigurationError when a provider is explicitly requested without required
    prerequisites (API key, base_url, or model for openai_compatible).
    """
    environ = env if env is not None else os.environ
    env_provider = environ.get("SCRIPT_REVIEWER_PROVIDER", "").strip().lower() or None
    env_model = environ.get("SCRIPT_REVIEWER_MODEL", "").strip() or None
    env_base_url = environ.get("SCRIPT_REVIEWER_BASE_URL", "").strip() or None
    env_api_key = environ.get("SCRIPT_REVIEWER_API_KEY", "").strip() or None

    explicit_provider = provider is not None or env_provider is not None or base_url is not None
    resolved_provider: ProviderName | None = provider
    if resolved_provider is None and env_provider is not None:
        if env_provider not in ("openai", "anthropic", "google", "openai_compatible"):
            raise ProviderConfigurationError(
                f"Invalid SCRIPT_REVIEWER_PROVIDER '{env_provider}'. "
                "Expected one of: openai, anthropic, google, openai_compatible."
            )
        resolved_provider = env_provider  # type: ignore[assignment]
    if resolved_provider is None and (base_url or env_base_url):
        resolved_provider = "openai_compatible"

    if (
        base_url is not None
        and base_url.strip()
        and resolved_provider is not None
        and resolved_provider != "openai_compatible"
    ):
        raise ProviderConfigurationError(
            f"base_url is only supported with provider='openai_compatible', "
            f"not provider='{resolved_provider}'."
        )

    resolved_key = api_key if api_key is not None else env_api_key
    resolved_base_url = (
        (base_url if base_url is not None else env_base_url)
        if resolved_provider == "openai_compatible"
        else None
    )

    if resolved_provider is None:
        for cand_provider, var_name in _VENDOR_ENV_ORDER:
            cand_key = environ.get(var_name, "").strip()
            if cand_key:
                resolved_provider = cand_provider
                resolved_key = resolved_key or cand_key
                break
        if resolved_provider is None:
            return None

    if resolved_provider == "openai_compatible":
        if not resolved_base_url:
            raise ProviderConfigurationError(
                "openai_compatible provider requires --base-url or SCRIPT_REVIEWER_BASE_URL."
            )
        _check_base_url_tls(resolved_base_url, warnings)
        resolved_model = model or env_model
        if not resolved_model:
            raise ProviderConfigurationError(
                "openai_compatible provider requires --model or SCRIPT_REVIEWER_MODEL."
            )
        # Never forward OPENAI_API_KEY to arbitrary openai_compatible endpoints.
        secret_key = SecretStr(resolved_key) if resolved_key else None
        return LLMConfig(
            provider=resolved_provider,
            model=resolved_model,
            api_key=secret_key,
            base_url=resolved_base_url,
            structured_output_mode=structured_output_mode,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    vendor_var = dict(_VENDOR_ENV_ORDER)[resolved_provider]
    if not resolved_key:
        resolved_key = environ.get(vendor_var, "").strip() or None
    if not resolved_key:
        if explicit_provider:
            raise ProviderConfigurationError(
                f"Provider '{resolved_provider}' requires an API key via "
                f"SCRIPT_REVIEWER_API_KEY, {vendor_var}, or explicit api_key."
            )
        return None

    resolved_model = model or env_model or DEFAULT_MODELS[resolved_provider]
    return LLMConfig(
        provider=resolved_provider,
        model=resolved_model,
        api_key=SecretStr(resolved_key),
        base_url=resolved_base_url,
        structured_output_mode=structured_output_mode,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        max_tokens=max_tokens,
        temperature=temperature,
    )


def build_llm_provider(config: LLMConfig) -> LLMProvider:
    """Lazily import and construct the pydantic-ai-slim LLMProvider adapter."""
    extra = _PROVIDER_EXTRA_HINT[config.provider]
    try:
        from script_reviewer.providers.pydantic_ai import PydanticAILLMProvider
    except ImportError as exc:
        raise ProviderConfigurationError(
            f"Missing dependencies for provider '{config.provider}'. "
            f"Install with: uv add 'script-reviewer[{extra}]'"
        ) from exc
    return PydanticAILLMProvider(config)
