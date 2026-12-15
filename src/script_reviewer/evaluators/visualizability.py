"""Criterion 11: Visualizability (Show, Don't Tell) evaluator."""

from __future__ import annotations

from pydantic import BaseModel, Field

from script_reviewer.context import EvalContext
from script_reviewer.languages.en import VISUAL_CUE_WORDS
from script_reviewer.models import (
    CriterionResult,
    EvaluationConfig,
    EvaluatorMeta,
    JudgeSpec,
    MetricValue,
    ScriptInput,
    Tier,
)
from script_reviewer.scoring import likert_to_unit, lower_bound_score, mean_or_none


class VisualizabilityJudgeOutput(BaseModel):
    """Structured LLM-as-a-Judge output for Visualizability."""

    broll_density_rating: int = Field(ge=1, le=5)
    visual_alignment_rating: int = Field(ge=1, le=5)
    rationale: str


class VisualizabilityEvaluator:
    """Evaluates how readily the script supports B-roll, visual cues, and scene changes."""

    meta = EvaluatorMeta(
        id="visualizability",
        display_name="Visualizability",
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
        del script, config
        total_words = len(ctx.full_words)
        visual_hits = sum(1 for w in ctx.full_words if w in VISUAL_CUE_WORDS)
        per_100w = round((visual_hits / total_words) * 100.0, 2) if total_words else 0.0

        return [
            MetricValue(
                name="visual_cue_per_100w",
                tier="core",
                raw_value=per_100w,
                normalized_score=lower_bound_score(per_100w, target=3.0, tolerance=3.0),
                unit="per_100_words",
                details="Concrete visual-cue and physical-action keywords per 100 words.",
            )
        ]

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
        del script, ctx, config
        return JudgeSpec(
            criterion_id=self.meta.id,
            group="script_craft",
            requires_source_text=False,
            output_model=VisualizabilityJudgeOutput,
            rubric_prompt=(
                "Evaluate how easily an editor can pair <hook> and <points> with compelling "
                "visuals, B-roll, on-screen graphics, or scene changes. Rate broll_density_rating "
                "(1-5) and visual_alignment_rating (1-5)."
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

        if not isinstance(judge_output, VisualizabilityJudgeOutput):
            return CriterionResult(
                criterion_id=self.meta.id,
                display_name=self.meta.display_name,
                category=self.meta.category,
                normalized_score=core_avg,
                status="degraded",
                executed_tiers=executed,
                skipped_tiers=dict(skipped_tiers),
                summary="Scored from concrete visual-cue keyword density (LLM unavailable).",
                metrics=metrics,
            )

        executed.append("llm")
        broll_score = likert_to_unit(judge_output.broll_density_rating)
        align_score = likert_to_unit(judge_output.visual_alignment_rating)
        llm_avg = mean_or_none([broll_score, align_score])
        metrics.extend(
            [
                MetricValue(
                    name="broll_density_rating",
                    tier="llm",
                    raw_value=judge_output.broll_density_rating,
                    normalized_score=broll_score,
                    unit="1-5",
                ),
                MetricValue(
                    name="visual_alignment_rating",
                    tier="llm",
                    raw_value=judge_output.visual_alignment_rating,
                    normalized_score=align_score,
                    unit="1-5",
                    details=judge_output.rationale,
                ),
            ]
        )
        return CriterionResult(
            criterion_id=self.meta.id,
            display_name=self.meta.display_name,
            category=self.meta.category,
            normalized_score=llm_avg,
            status="complete",
            executed_tiers=executed,
            skipped_tiers=dict(skipped_tiers),
            summary=judge_output.rationale,
            metrics=metrics,
        )
