"""Multi-provider LLM adapter backed by pydantic-ai-slim."""

from __future__ import annotations

import time
from typing import Any, TypeVar

from pydantic import BaseModel

from script_reviewer.exceptions import ProviderConfigurationError
from script_reviewer.models import LLMCallTelemetry, LLMConfig, StructuredOutputMode

TModel = TypeVar("TModel", bound=BaseModel)


def _redact_secret(message: str, secret: str | None) -> str:
    if not secret:
        return message
    return message.replace(secret, "***REDACTED***")


def _is_structured_capability_error(exc: Exception) -> bool:
    text = str(exc).lower()
    specific_markers = (
        "response_format",
        "json_schema",
        "structured output",
        "tool_choice",
        "tool calling",
        "tool use",
        "function calling",
        "tools are not supported",
        "does not support tools",
        "doesn't support tools",
    )
    if any(marker in text for marker in specific_markers):
        return True
    if "not supported" in text or "unsupported" in text:
        capability_nouns = ("tool", "function", "schema", "json", "format", "structured")
        return any(noun in text for noun in capability_nouns)
    return False


class PydanticAILLMProvider:
    """Implements LLMProvider using pydantic-ai-slim with explicit provider/model wiring."""

    def __init__(self, config: LLMConfig) -> None:
        self._config = config
        self._resolved_mode: StructuredOutputMode = config.structured_output_mode
        self._model = self._build_model(config)

    @property
    def provider_name(self) -> str:
        return self._config.provider

    @property
    def model_name(self) -> str:
        return self._config.model

    @staticmethod
    def _build_model(config: LLMConfig) -> Any:
        api_key = config.api_key.get_secret_value() if config.api_key is not None else None

        if config.provider in ("openai", "openai_compatible"):
            try:
                from pydantic_ai.models.openai import OpenAIChatModel
                from pydantic_ai.providers.openai import OpenAIProvider
            except ImportError as exc:
                raise ProviderConfigurationError(
                    "OpenAI / openai_compatible provider requires the 'openai' extra: "
                    "uv add 'script-reviewer[openai]'"
                ) from exc
            provider_kwargs: dict[str, Any] = {}
            if config.base_url:
                provider_kwargs["base_url"] = config.base_url
            # Local OpenAI-compatible servers (e.g. Ollama) accept a placeholder key.
            provider_kwargs["api_key"] = api_key or "not-required"
            return OpenAIChatModel(config.model, provider=OpenAIProvider(**provider_kwargs))

        if config.provider == "anthropic":
            try:
                from pydantic_ai.models.anthropic import AnthropicModel
                from pydantic_ai.providers.anthropic import AnthropicProvider
            except ImportError as exc:
                raise ProviderConfigurationError(
                    "Anthropic provider requires the 'anthropic' extra: "
                    "uv add 'script-reviewer[anthropic]'"
                ) from exc
            return AnthropicModel(
                config.model,
                provider=AnthropicProvider(api_key=api_key),
            )

        if config.provider == "google":
            try:
                from pydantic_ai.models.google import GoogleModel
                from pydantic_ai.providers.google import GoogleProvider
            except ImportError as exc:
                raise ProviderConfigurationError(
                    "Google provider requires the 'google' extra: "
                    "uv add 'script-reviewer[google]'"
                ) from exc
            return GoogleModel(
                config.model,
                provider=GoogleProvider(api_key=api_key),
            )

        raise ProviderConfigurationError(f"Unsupported provider: {config.provider}")

    def _wrap_output_type(
        self, response_model: type[TModel], mode: StructuredOutputMode
    ) -> Any:
        from pydantic_ai.output import NativeOutput, PromptedOutput, ToolOutput

        if mode == "native":
            return NativeOutput(response_model)
        if mode == "tool":
            return ToolOutput(response_model)
        if mode == "prompted":
            return PromptedOutput(response_model)
        return response_model

    async def complete_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        *,
        pass_name: str = "judge",
    ) -> tuple[TModel, LLMCallTelemetry]:
        from pydantic_ai import Agent

        secret = (
            self._config.api_key.get_secret_value() if self._config.api_key is not None else None
        )
        settings: dict[str, Any] = {
            "max_tokens": self._config.max_tokens,
            "timeout": self._config.timeout_seconds,
        }
        if self._config.temperature is not None:
            settings["temperature"] = self._config.temperature

        start = time.perf_counter()
        try:
            result = await self._run_agent(
                Agent,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=response_model,
                mode=self._resolved_mode,
                settings=settings,
            )
        except Exception as exc:
            if (
                self._resolved_mode == "auto"
                and _is_structured_capability_error(exc)
            ):
                try:
                    result = await self._run_agent(
                        Agent,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        response_model=response_model,
                        mode="prompted",
                        settings=settings,
                    )
                    self._resolved_mode = "prompted"
                except Exception as fallback_exc:
                    raise RuntimeError(
                        _redact_secret(str(fallback_exc), secret)
                    ) from fallback_exc
            else:
                raise RuntimeError(_redact_secret(str(exc), secret)) from exc

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        raw_usage = result.usage
        usage = raw_usage() if callable(raw_usage) else raw_usage
        retries = max(0, int(getattr(usage, "requests", 1) or 1) - 1)
        telemetry = LLMCallTelemetry(
            pass_name=pass_name,
            provider=self._config.provider,
            model=self._config.model,
            latency_ms=latency_ms,
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
            retries=retries,
        )
        return result.output, telemetry

    async def _run_agent(
        self,
        agent_cls: Any,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        mode: StructuredOutputMode,
        settings: dict[str, Any],
    ) -> Any:
        output_type = self._wrap_output_type(response_model, mode)
        agent = agent_cls(
            model=self._model,
            output_type=output_type,
            system_prompt=system_prompt,
            retries=self._config.max_retries,
            model_settings=settings,
        )
        return await agent.run(user_prompt)
