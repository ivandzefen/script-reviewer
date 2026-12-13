"""Phase 1 unit tests: models, language validation, EvalContext, and scoring math."""

from __future__ import annotations

import pytest
from pydantic import SecretStr, ValidationError

from script_reviewer.context import EvalContext
from script_reviewer.exceptions import UnsupportedLanguageError
from script_reviewer.models import EvaluationConfig, LLMConfig, ScriptInput
from script_reviewer.scoring import (
    band_score,
    likert_to_unit,
    lower_bound_score,
    upper_bound_score,
    weighted_blend,
)


def test_script_input_validation_and_locale_normalization() -> None:
    script = ScriptInput(
        hook="  Why wait?  ",
        points=["  First point.  ", "Second point."],
        source_text="   ",
        language="en-US",
    )
    assert script.hook == "Why wait?"
    assert script.points == ["First point.", "Second point."]
    assert script.source_text is None
    assert script.language == "en"


def test_script_input_rejects_empty_hook_points_and_unsupported_language() -> None:
    with pytest.raises(ValidationError):
        ScriptInput(hook="   ", points=["Valid point."])

    with pytest.raises(ValidationError):
        ScriptInput(hook="Valid hook", points=[])

    with pytest.raises(ValidationError):
        ScriptInput(hook="Valid hook", points=["Valid", "   "])

    with pytest.raises(UnsupportedLanguageError):
        ScriptInput(hook="Bonjour tout le monde", points=["Un point."], language="fr")


def test_evaluation_config_bounds() -> None:
    cfg = EvaluationConfig(target_duration_seconds=(20.0, 40.0), wpm_range=(120.0, 150.0))
    assert cfg.target_duration_seconds == (20.0, 40.0)

    with pytest.raises(ValidationError):
        EvaluationConfig(target_duration_seconds=(50.0, 30.0))

    with pytest.raises(ValidationError):
        EvaluationConfig(wpm_range=(0.0, 150.0))


def test_llm_config_redacts_secret_and_requires_base_url_for_compatible() -> None:
    cfg = LLMConfig(provider="openai", model="gpt-4o-mini", api_key=SecretStr("sk-super-secret"))
    dumped = cfg.model_dump_json()
    assert "sk-super-secret" not in dumped
    assert "sk-super-secret" not in repr(cfg)

    with pytest.raises(ValidationError):
        LLMConfig(provider="openai_compatible", model="llama3.2")


def test_eval_context_lazy_memoization_and_immutability(baseline_script: ScriptInput) -> None:
    ctx = EvalContext(script=baseline_script)
    first_words = ctx.full_words
    second_words = ctx.full_words
    assert first_words is second_words
    assert len(ctx.hook_words) == 10
    assert len(ctx.point_words) == 3
    assert len(ctx.sentences) >= 4

    with pytest.raises(AttributeError):
        ctx.script = baseline_script  # type: ignore[misc]


def test_scoring_math_boundaries() -> None:
    assert band_score(35.0, 30.0, 45.0, tolerance=15.0) == 1.0
    assert band_score(22.5, 30.0, 45.0, tolerance=15.0) == pytest.approx(0.5)
    assert band_score(60.0, 30.0, 45.0, tolerance=15.0) == 0.0
    assert band_score(90.0, 30.0, 45.0, tolerance=15.0) == 0.0

    assert upper_bound_score(10.0, target=15.0, tolerance=10.0) == 1.0
    assert upper_bound_score(20.0, target=15.0, tolerance=10.0) == pytest.approx(0.5)
    assert upper_bound_score(30.0, target=15.0, tolerance=10.0) == 0.0

    assert lower_bound_score(3.0, target=3.0, tolerance=3.0) == 1.0
    assert lower_bound_score(1.5, target=3.0, tolerance=3.0) == pytest.approx(0.5)
    assert lower_bound_score(0.0, target=3.0, tolerance=3.0) == 0.0

    assert likert_to_unit(1) == 0.0
    assert likert_to_unit(3) == 0.5
    assert likert_to_unit(5) == 1.0

    assert weighted_blend([(1.0, 0.7), (0.0, 0.3)]) == pytest.approx(0.7)
