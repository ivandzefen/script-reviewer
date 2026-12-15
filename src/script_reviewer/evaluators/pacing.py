"""Criterion 9: Pacing & Duration Fit evaluator."""

from __future__ import annotations

from pydantic import BaseModel, Field

from script_reviewer.context import EvalContext
from script_reviewer.models import (
    CriterionResult,
    EvaluationConfig,
    EvaluatorMeta,
    JudgeSpec,
    MetricValue,
    ScriptInput,
    Tier,
)
from script_reviewer.scoring import (
    band_score,
    likert_to_unit,
    mean_or_none,
    upper_bound_score,
    weighted_blend,
)


class PacingJudgeOutput(BaseModel):
    """Structured LLM-as-a-Judge output for Pacing & Duration Fit."""

    pacing_consistency_rating: int = Field(ge=1, le=5)
    rationale: str


class PacingEvaluator:
    """Evaluates whether the script fits the target 30-45s vertical short runtime."""

    meta = EvaluatorMeta(
        id="pacing",
        display_name="Pacing & Duration Fit",
        category="production",
        requires_source_text=False,
        requires_llm_for_score=False,
    )

    def evaluate_core(
        self,
        script: ScriptInput,
        ctx: EvalContext,
        config: EvaluationConfig,
    ) -> list[MetricValue]:
        del script
        total_words = len(ctx.full_words)
        midpoint_wpm = (config.wpm_range[0] + config.wpm_range[1]) / 2.0
        est_duration = round((total_words / midpoint_wpm) * 60.0, 2)
        min_dur, max_dur = config.target_duration_seconds

        metrics: list[MetricValue] = [
            MetricValue(
                name="total_words",
                tier="core",
                raw_value=total_words,
                normalized_score=None,
                unit="words",
            ),
            MetricValue(
                name="estimated_duration_s",
                tier="core",
                raw_value=est_duration,
                normalized_score=band_score(est_duration, min_dur, max_dur, tolerance=15.0),
                unit="seconds",
                details=(
                    f"Estimated at {midpoint_wpm:.0f} WPM "
                    f"(target {min_dur:.0f}-{max_dur:.0f}s)."
                ),
            ),
        ]

        if len(ctx.point_words) >= 2:
            point_counts = [len(pw) for pw in ctx.point_words]
            body_words = sum(point_counts)
            max_share = round(max(point_counts) / body_words, 4) if body_words > 0 else 0.0
            metrics.append(
                MetricValue(
                    name="max_point_share",
                    tier="core",
                    raw_value=max_share,
                    normalized_score=upper_bound_score(max_share, target=0.55, tolerance=0.30),
                    unit="ratio",
                    details="Largest single-point share of supporting body words (target <= 0.55).",
                )
            )
        else:
            metrics.append(
                MetricValue(
                    name="max_point_share",
                    tier="core",
                    raw_value=None,
                    normalized_score=None,
                    details="insufficient_points (requires >= 2 supporting points).",
                )
            )
        return metrics

    def evaluate_ml(
        self,
        script: ScriptInput,
        ctx: EvalContext,
        config: EvaluationConfig,
    ) -> list[MetricValue]:
        del script, ctx, config
        return []

    def judge_spec(
        self,
        script: ScriptInput,
        ctx: EvalContext,
        config: EvaluationConfig,
    ) -> JudgeSpec | None:
        del script, ctx
        min_dur, max_dur = config.target_duration_seconds
        return JudgeSpec(
            criterion_id=self.meta.id,
            group="script_craft",
            requires_source_text=False,
            output_model=PacingJudgeOutput,
            rubric_prompt=(
                f"Evaluate whether <hook> and <points> fit a {min_dur:.0f}-{max_dur:.0f} second "
                "vertical short without rushing or dragging, and whether ideas are balanced across "
                "points. Rate pacing_consistency_rating from 1 to 5."
            ),
        )

    def combine(
        self,
        core_metrics: list[MetricValue],
        judge_output: BaseModel | None,
        skipped_tiers: dict[Tier, str],
        config: EvaluationConfig,
    ) -> CriterionResult:
        del config
        metrics = list(core_metrics)
        core_scores = [m.normalized_score for m in core_metrics if m.normalized_score is not None]
        core_avg = mean_or_none(core_scores)
        executed: list[Tier] = ["core"] if core_metrics else []

        if not isinstance(judge_output, PacingJudgeOutput):
            return CriterionResult(
                criterion_id=self.meta.id,
                display_name=self.meta.display_name,
                category=self.meta.category,
                normalized_score=core_avg,
                status="degraded",
                executed_tiers=executed,
                skipped_tiers=dict(skipped_tiers),
                summary="Scored from objective timing and point-balance metrics (LLM unavailable).",
                metrics=metrics,
            )

        executed.append("llm")
        llm_score = likert_to_unit(judge_output.pacing_consistency_rating)
        final_score = (
            weighted_blend([(core_avg, 0.7), (llm_score, 0.3)])
            if core_avg is not None
            else llm_score
        )
        metrics.append(
            MetricValue(
                name="pacing_consistency_rating",
                tier="llm",
                raw_value=judge_output.pacing_consistency_rating,
                normalized_score=llm_score,
                unit="1-5",
                details=judge_output.rationale,
            )
        )
        return CriterionResult(
            criterion_id=self.meta.id,
            display_name=self.meta.display_name,
            category=self.meta.category,
            normalized_score=final_score,
            status="complete",
            executed_tiers=executed,
            skipped_tiers=dict(skipped_tiers),
            summary=judge_output.rationale,
            metrics=metrics,
        )
