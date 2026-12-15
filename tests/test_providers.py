"""Phase 3 unit tests: provider resolution, explicit api_key wiring, redaction, fallback."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, SecretStr

from script_reviewer.exceptions import ProviderConfigurationError
from script_reviewer.models import LLMConfig
from script_reviewer.providers import build_llm_provider, resolve_llm_config
from script_reviewer.providers.pydantic_ai import (
    PydanticAILLMProvider,
    _is_structured_capability_error,
    _redact_secret,
)


def test_resolve_llm_config_returns_none_when_unconfigured() -> None:
    assert resolve_llm_config(env={}) is None


def test_resolve_llm_config_vendor_env_tie_breaking_order() -> None:
    cfg = resolve_llm_config(
        env={
            "ANTHROPIC_API_KEY": "ant-key",
            "GEMINI_API_KEY": "gem-key",
            "OPENAI_API_KEY": "oai-key",
        }
    )
    assert cfg is not None
    assert cfg.provider == "openai"
    assert cfg.model == "gpt-4o-mini"
    assert cfg.api_key is not None
    assert cfg.api_key.get_secret_value() == "oai-key"


def test_resolve_llm_config_explicit_provider_missing_key_raises() -> None:
    with pytest.raises(ProviderConfigurationError, match="ANTHROPIC_API_KEY"):
        resolve_llm_config(provider="anthropic", env={})


def test_openai_compatible_never_forwards_openai_api_key_and_warns_non_tls() -> None:
    warnings: list[str] = []
    cfg = resolve_llm_config(
        provider="openai_compatible",
        model="llama3.2",
        base_url="http://remote-vllm.internal:8000/v1",
        env={"OPENAI_API_KEY": "sk-should-not-leak"},
        warnings=warnings,
    )
    assert cfg is not None
    assert cfg.api_key is None
    assert any("non-TLS" in w for w in warnings)

    with pytest.raises(ProviderConfigurationError, match="base-url"):
        resolve_llm_config(provider="openai_compatible", model="llama3.2", env={})


def test_build_llm_provider_constructs_explicit_models_and_redacts_secrets() -> None:
    for provider, model in (
        ("openai", "gpt-4o-mini"),
        ("anthropic", "claude-haiku-4-5"),
        ("google", "gemini-2.5-flash"),
    ):
        cfg = LLMConfig(
            provider=provider,  # type: ignore[arg-type]
            model=model,
            api_key=SecretStr("super-secret-token-123"),
        )
        adapter = build_llm_provider(cfg)
        assert isinstance(adapter, PydanticAILLMProvider)

    redacted = _redact_secret(
        "Auth failed with key super-secret-token-123",
        "super-secret-token-123",
    )
    assert "super-secret-token-123" not in redacted
    assert "***REDACTED***" in redacted


class _MiniSchema(BaseModel):
    score: int


async def test_pydantic_ai_provider_prompted_fallback_on_capability_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = LLMConfig(
        provider="openai_compatible",
        model="local-llm",
        base_url="http://localhost:11434/v1",
        structured_output_mode="auto",
    )
    adapter = PydanticAILLMProvider(cfg)
    seen_modes: list[str] = []

    class _FakeUsage:
        input_tokens = 42
        output_tokens = 15
        requests = 1

    class _FakeResult:
        output = _MiniSchema(score=5)
        usage = _FakeUsage()

    async def _fake_run_agent(
        self: PydanticAILLMProvider,
        agent_cls: object,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[BaseModel],
        mode: str,
        settings: dict[str, object],
    ) -> _FakeResult:
        del self, agent_cls, system_prompt, user_prompt, response_model, settings
        seen_modes.append(mode)
        if mode == "auto":
            raise RuntimeError("400 Bad Request: tool calling is not supported by this model")
        return _FakeResult()

    monkeypatch.setattr(PydanticAILLMProvider, "_run_agent", _fake_run_agent)
    parsed, telemetry = await adapter.complete_structured("sys", "usr", _MiniSchema)
    assert parsed.score == 5
    assert seen_modes == ["auto", "prompted"]
    assert telemetry.input_tokens == 42
    assert telemetry.output_tokens == 15


def test_env_base_url_does_not_leak_to_openai_and_explicit_base_url_rejected() -> None:
    cfg = resolve_llm_config(
        provider="openai",
        env={
            "OPENAI_API_KEY": "sk-real-key",
            "SCRIPT_REVIEWER_BASE_URL": "http://untrusted.internal:8000/v1",
        },
    )
    assert cfg is not None
    assert cfg.provider == "openai"
    assert cfg.base_url is None

    with pytest.raises(ProviderConfigurationError, match="base_url is only supported"):
        resolve_llm_config(
            provider="openai",
            base_url="http://untrusted.internal:8000/v1",
            env={"OPENAI_API_KEY": "sk-real-key"},
        )

    ci_cfg = resolve_llm_config(
        env={"SCRIPT_REVIEWER_PROVIDER": "OpenAI", "OPENAI_API_KEY": "sk-real-key"}
    )
    assert ci_cfg is not None
    assert ci_cfg.provider == "openai"


def test_capability_error_detection_avoids_false_positives() -> None:
    assert _is_structured_capability_error(RuntimeError("response_format is not supported"))
    assert _is_structured_capability_error(RuntimeError("tool calling is not supported"))
    assert _is_structured_capability_error(RuntimeError("unsupported json_schema"))
    assert not _is_structured_capability_error(RuntimeError("internal monitoring tool timeout"))
    assert not _is_structured_capability_error(RuntimeError("403 unsupported region"))


def test_wrap_output_type_modes() -> None:
    from pydantic_ai.output import NativeOutput, PromptedOutput, ToolOutput

    cfg = LLMConfig(
        provider="openai_compatible",
        model="local-llm",
        base_url="http://localhost:11434/v1",
    )
    adapter = PydanticAILLMProvider(cfg)
    assert isinstance(adapter._wrap_output_type(_MiniSchema, "native"), NativeOutput)
    assert isinstance(adapter._wrap_output_type(_MiniSchema, "tool"), ToolOutput)
    assert isinstance(adapter._wrap_output_type(_MiniSchema, "prompted"), PromptedOutput)
    assert adapter._wrap_output_type(_MiniSchema, "auto") is _MiniSchema


async def test_complete_structured_redacts_secret_and_skips_fallback_on_auth_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = LLMConfig(
        provider="openai",
        model="gpt-4o-mini",
        api_key=SecretStr("sk-very-secret-value"),
    )
    adapter = PydanticAILLMProvider(cfg)
    seen_modes: list[str] = []

    async def _failing_run_agent(
        self: PydanticAILLMProvider,
        agent_cls: object,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[BaseModel],
        mode: str,
        settings: dict[str, object],
    ) -> object:
        del self, agent_cls, system_prompt, user_prompt, response_model, settings
        seen_modes.append(mode)
        raise RuntimeError("401 Unauthorized for key sk-very-secret-value in billing tool")

    monkeypatch.setattr(PydanticAILLMProvider, "_run_agent", _failing_run_agent)
    with pytest.raises(RuntimeError) as exc_info:
        await adapter.complete_structured("sys", "usr", _MiniSchema)
    assert "sk-very-secret-value" not in str(exc_info.value)
    assert "***REDACTED***" in str(exc_info.value)
    assert seen_modes == ["auto"]
