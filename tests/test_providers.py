"""Phase 3 unit tests: provider resolution, explicit api_key wiring, redaction, fallback."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, SecretStr

from script_reviewer.exceptions import ProviderConfigurationError
from script_reviewer.models import LLMConfig
from script_reviewer.providers import build_llm_provider, resolve_llm_config
from script_reviewer.providers.pydantic_ai import PydanticAILLMProvider, _redact_secret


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

        def usage(self) -> _FakeUsage:
            return _FakeUsage()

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
