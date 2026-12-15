"""Criterion 7: Ending & Loop Strength evaluator."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from script_reviewer.context import EvalContext
from script_reviewer.languages.en import CTA_PHRASES
from script_reviewer.ml import cosine_similarity
from script_reviewer.models import (
    CriterionResult,
    EvaluationConfig,
    EvaluatorMeta,
    JudgeSpec,
    MetricValue,
    ScriptInput,
    Tier,
)
from script_reviewer.scoring import likert_to_unit, mean_or_none

_CTA_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(phrase) for phrase in CTA_PHRASES) + r")\b",
    re.IGNORECASE,
)


class EndingLoopJudgeOutput(BaseModel):
    """Structured LLM-as-a-Judge output for Ending & Loop Strength."""

    wrap_up_loop_rating: int = Field(ge=1, le=5)
    feels_abrupt: bool
    rationale: str


class EndingLoopEvaluator:
    """Evaluates how cleanly the script concludes, prompts action, or loops into the hook."""

    meta = EvaluatorMeta(
        id="ending_loop",
        display_name="Ending & Loop Strength",
        category="narrative",
        requires_source_text=False,
        requires_llm_for_score=False,
        supports_ml=True,
    )

    def evaluate_core(
        self,
        script: ScriptInput,
        ctx: EvalContext,
        config: EvaluationConfig,
    ) -> list[MetricValue]:
        del config
        final_point = script.points[-1]
        has_cta = _CTA_RE.search(final_point.replace("’", "'")) is not None
        final_word_count = len(ctx.point_words[-1])
        ends_cleanly = final_point.endswith((".", "!", "?"))
        is_complete = final_word_count >= 4 and ends_cleanly

        return [
            MetricValue(
                name="has_cta",
                tier="core",
                raw_value=has_cta,
                normalized_score=1.0 if has_cta else 0.5,
                details=(
                    "CTA phrases detected (0.5 baseline when absent, since loop endings omit CTAs)."
                ),
            ),
            MetricValue(
                name="final_line_complete",
                tier="core",
                raw_value=is_complete,
                normalized_score=1.0 if is_complete else 0.3,
                details=(
                    f"Final point has {final_word_count} words "
                    f"and terminal punctuation={ends_cleanly}."
                ),
            ),
        ]

    def evaluate_ml(
        self,
        script: ScriptInput,
        ctx: EvalContext,
        config: EvaluationConfig,
    ) -> list[MetricValue]:
        del script, config
        if (
            ctx.ml_backend is None
            or ctx.hook_embedding is None
            or not ctx.point_embeddings
        ):
            return []
        loop_sim = round(cosine_similarity(ctx.point_embeddings[-1], ctx.hook_embedding), 4)
        return [
            MetricValue(
                name="final_to_hook_semantic_similarity",
                tier="ml",
                raw_value=loop_sim,
                normalized_score=None,
                unit="cosine",
                details="Diagnostic embedding similarity between final point and opening hook.",
            )
        ]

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
            output_model=EndingLoopJudgeOutput,
            rubric_prompt=(
                "Evaluate how effectively the final line of <points> wraps up the video, prompts "
                "action (when appropriate), or loops naturally back into <hook>. Set feels_abrupt "
                "to true if the ending cuts off awkwardly. Rate wrap_up_loop_rating from 1 to 5."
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
        core_scores = [
            m.normalized_score
            for m in metrics
            if m.tier == "core" and m.normalized_score is not None
        ]
        core_avg = mean_or_none(core_scores)
        executed: list[Tier] = []
        if any(m.tier == "core" for m in metrics):
            executed.append("core")
        if any(m.tier == "ml" for m in metrics):
            executed.append("ml")

        if not isinstance(judge_output, EndingLoopJudgeOutput):
            return CriterionResult(
                criterion_id=self.meta.id,
                display_name=self.meta.display_name,
                category=self.meta.category,
                normalized_score=core_avg,
                status="degraded",
                executed_tiers=executed,
                skipped_tiers=dict(skipped_tiers),
                summary="Scored from CTA and ending completeness heuristics (LLM unavailable).",
                metrics=metrics,
            )

        executed.append("llm")
        llm_score = likert_to_unit(judge_output.wrap_up_loop_rating)
        metrics.extend(
            [
                MetricValue(
                    name="wrap_up_loop_rating",
                    tier="llm",
                    raw_value=judge_output.wrap_up_loop_rating,
                    normalized_score=llm_score,
                    unit="1-5",
                    details=judge_output.rationale,
                ),
                MetricValue(
                    name="feels_abrupt",
                    tier="llm",
                    raw_value=judge_output.feels_abrupt,
                    normalized_score=None,
                ),
            ]
        )
        return CriterionResult(
            criterion_id=self.meta.id,
            display_name=self.meta.display_name,
            category=self.meta.category,
            normalized_score=llm_score,
            status="complete",
            executed_tiers=executed,
            skipped_tiers=dict(skipped_tiers),
            summary=judge_output.rationale,
            metrics=metrics,
        )
