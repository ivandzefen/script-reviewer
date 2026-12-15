"""Phase 2 unit tests: all 11 evaluators' core metrics, blending, and abstention."""

from __future__ import annotations

import pytest

from script_reviewer.context import EvalContext
from script_reviewer.evaluators import EVALUATOR_REGISTRY, resolve_evaluators
from script_reviewer.evaluators.accuracy import AccuracyJudgeOutput
from script_reviewer.evaluators.pacing import PacingJudgeOutput
from script_reviewer.models import EvaluationConfig, ScriptInput


def test_registry_has_all_11_criteria_and_filtering() -> None:
    assert len(EVALUATOR_REGISTRY) == 11
    subset = resolve_evaluators(only=["pacing", "clarity", "flow"], exclude=["flow"])
    assert [e.meta.id for e in subset] == ["pacing", "clarity"]

    with pytest.raises(ValueError, match="Unknown evaluator"):
        resolve_evaluators(only=["nonexistent"])


def test_all_11_evaluators_run_core_and_apply_abstention(baseline_script: ScriptInput) -> None:
    ctx = EvalContext(script=baseline_script)
    config = EvaluationConfig()

    abstain_ids = {"accuracy", "relevance", "payoff"}
    for cid, evaluator in EVALUATOR_REGISTRY.items():
        core_metrics = evaluator.evaluate_core(baseline_script, ctx, config)
        assert len(core_metrics) >= 1
        result = evaluator.combine(core_metrics, None, {"llm": "llm_disabled"}, config)
        if cid in abstain_ids:
            assert result.status == "skipped"
            assert result.normalized_score is None
        else:
            assert result.status == "degraded"
            assert result.normalized_score is not None
            assert 0.0 <= result.normalized_score <= 1.0


def test_accuracy_detects_hallucinated_numbers(hallucinated_number_script: ScriptInput) -> None:
    evaluator = EVALUATOR_REGISTRY["accuracy"]
    ctx = EvalContext(script=hallucinated_number_script)
    config = EvaluationConfig()
    core = evaluator.evaluate_core(hallucinated_number_script, ctx, config)
    assert core[0].name == "number_date_overlap_ratio"
    assert core[0].raw_value == 0.0

    combined = evaluator.combine(
        core,
        AccuracyJudgeOutput(
            claims=["95% lost in 2019"],
            unsupported_claims=["95% lost in 2019"],
            fidelity_rating=1,
            rationale="Numbers contradict source.",
        ),
        {},
        config,
    )
    assert combined.status == "complete"
    assert combined.normalized_score == 0.0


def test_pacing_scores_baseline_high_and_over_length_low(
    baseline_script: ScriptInput,
    over_length_script: ScriptInput,
) -> None:
    evaluator = EVALUATOR_REGISTRY["pacing"]
    config = EvaluationConfig()

    base_core = evaluator.evaluate_core(baseline_script, EvalContext(baseline_script), config)
    base_res = evaluator.combine(
        base_core,
        PacingJudgeOutput(pacing_consistency_rating=5, rationale="Balanced."),
        {},
        config,
    )
    assert base_res.status == "complete"
    assert base_res.normalized_score is not None
    assert base_res.normalized_score > 0.8

    long_core = evaluator.evaluate_core(over_length_script, EvalContext(over_length_script), config)
    long_res = evaluator.combine(long_core, None, {"llm": "llm_disabled"}, config)
    assert long_res.status == "degraded"
    assert long_res.normalized_score is not None
    assert long_res.normalized_score < 0.6


def test_single_point_script_handles_flow_and_pacing_edges(
    single_point_script: ScriptInput,
) -> None:
    ctx = EvalContext(script=single_point_script)
    config = EvaluationConfig()

    flow_metrics = EVALUATOR_REGISTRY["flow"].evaluate_core(single_point_script, ctx, config)
    jaccard_metric = next(m for m in flow_metrics if m.name == "adjacent_point_jaccard")
    assert jaccard_metric.raw_value is None
    assert jaccard_metric.details is not None
    assert "insufficient_points" in jaccard_metric.details

    pacing_metrics = EVALUATOR_REGISTRY["pacing"].evaluate_core(single_point_script, ctx, config)
    share_metric = next(m for m in pacing_metrics if m.name == "max_point_share")
    assert share_metric.raw_value is None
    assert share_metric.details is not None
    assert "insufficient_points" in share_metric.details


def test_missing_source_text_returns_no_judge_spec_for_fidelity(
    no_source_script: ScriptInput,
) -> None:
    ctx = EvalContext(script=no_source_script)
    config = EvaluationConfig()
    for cid in ("accuracy", "relevance"):
        evaluator = EVALUATOR_REGISTRY[cid]
        assert evaluator.evaluate_core(no_source_script, ctx, config) == []
        assert evaluator.judge_spec(no_source_script, ctx, config) is None


def test_accuracy_distinguishes_percentages_from_plain_numbers() -> None:
    script = ScriptInput(
        hook="Batteries lose 12% capacity fast.",
        points=["Only 12% remains after testing."],
        source_text="The test lasted 12 months with no capacity loss.",
    )
    core = EVALUATOR_REGISTRY["accuracy"].evaluate_core(
        script, EvalContext(script), EvaluationConfig()
    )
    assert core[0].raw_value == 0.0
    assert core[0].details is not None
    assert "12%" in core[0].details


def test_flow_and_ending_loop_word_boundary_matching() -> None:
    script = ScriptInput(
        hook="Why do gadgets fail early?",
        points=[
            "Someone bought a new smartwatch yesterday.",
            "Nowhere did the shareholder commentary mention heat.",
        ],
    )
    ctx = EvalContext(script)
    cfg = EvaluationConfig()

    flow_metrics = EVALUATOR_REGISTRY["flow"].evaluate_core(script, ctx, cfg)
    marker_metric = next(m for m in flow_metrics if m.name == "discourse_marker_ratio")
    assert marker_metric.raw_value == 0.0

    ending_metrics = EVALUATOR_REGISTRY["ending_loop"].evaluate_core(script, ctx, cfg)
    cta_metric = next(m for m in ending_metrics if m.name == "has_cta")
    assert cta_metric.raw_value is False


def test_clarity_preserves_hyphenated_words_and_decimals_in_breath_groups() -> None:
    script = ScriptInput(
        hook="Fast-charge mode hits 3.5 volts in short-form tests.",
        points=["High-voltage charging raises lithium-ion heat by 2.5 degrees."],
    )
    core = EVALUATOR_REGISTRY["clarity"].evaluate_core(
        script, EvalContext(script), EvaluationConfig()
    )
    max_breath = next(m for m in core if m.name == "max_breath_group_words")
    # Entire first sentence stays one breath group (11 word tokens, not split on '-' or '.')
    assert max_breath.raw_value == 11


def test_spoken_naturalness_avoids_digraph_and_dental_false_positives() -> None:
    normal = ScriptInput(
        hook="Watch that the first thing works right there.",
        points=["Think about how this thing helps you."],
    )
    normal_core = EVALUATOR_REGISTRY["spoken_naturalness"].evaluate_core(
        normal, EvalContext(normal), EvaluationConfig()
    )
    normal_twister = next(m for m in normal_core if m.name == "tongue_twister_density")
    assert normal_twister.raw_value == 0.0

    twister = ScriptInput(
        hook="She sells six scripts.",
        points=["Strengths prompts stretch strict schedules."],
    )
    twister_core = EVALUATOR_REGISTRY["spoken_naturalness"].evaluate_core(
        twister, EvalContext(twister), EvaluationConfig()
    )
    twister_metric = next(m for m in twister_core if m.name == "tongue_twister_density")
    assert isinstance(twister_metric.raw_value, float)
    assert twister_metric.raw_value > 0.0
