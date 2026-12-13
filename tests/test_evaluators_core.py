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
