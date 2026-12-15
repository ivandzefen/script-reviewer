"""Criterion 6: Engagement evaluator."""

from __future__ import annotations

import statistics

from pydantic import BaseModel, Field

from script_reviewer.context import EvalContext, tokenize_words
from script_reviewer.languages.en import DIRECT_ADDRESS_WORDS
from script_reviewer.models import (
    CriterionResult,
    EvaluationConfig,
    EvaluatorMeta,
    JudgeSpec,
    MetricValue,
    ScriptInput,
    Tier,
)
from script_reviewer.scoring import band_score, likert_to_unit, mean_or_none


class EngagementJudgeOutput(BaseModel):
    """Structured LLM-as-a-Judge output for Engagement."""

    retention_interest_rating: int = Field(ge=1, le=5)
    has_curiosity_gap: bool
    rationale: str


class EngagementEvaluator:
    """Evaluates how well the script sustains curiosity, rhythm, and audience interest."""

    meta = EvaluatorMeta(
        id="engagement",
        display_name="Engagement",
        category="narrative",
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
        direct_hits = sum(1 for w in ctx.full_words if w in DIRECT_ADDRESS_WORDS)
        per_100w = round((direct_hits / total_words) * 100.0, 2) if total_words else 0.0

        metrics: list[MetricValue] = [
            MetricValue(
                name="direct_address_per_100w",
                tier="core",
                raw_value=per_100w,
                normalized_score=band_score(per_100w, 1.5, 8.0, tolerance=4.0),
                unit="per_100_words",
                details="Frequency of second-person audience address (you/your).",
            )
        ]

        sent_lengths = [len(tokenize_words(s)) for s in ctx.sentences if tokenize_words(s)]
        if len(sent_lengths) >= 2:
            mean_len = statistics.mean(sent_lengths)
            cv = round(statistics.pstdev(sent_lengths) / mean_len, 4) if mean_len > 0 else 0.0
            metrics.append(
                MetricValue(
                    name="sentence_length_cv",
                    tier="core",
                    raw_value=cv,
                    normalized_score=band_score(cv, 0.25, 0.75, tolerance=0.35),
                    unit="cv",
                    details="Coefficient of variation in sentence lengths.",
                )
            )
        else:
            metrics.append(
                MetricValue(
                    name="sentence_length_cv",
                    tier="core",
                    raw_value=None,
                    normalized_score=None,
                    details="insufficient_sentences (requires >= 2 sentences).",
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
        del script, ctx, config
        return JudgeSpec(
            criterion_id=self.meta.id,
            group="script_craft",
            requires_source_text=False,
            output_model=EngagementJudgeOutput,
            rubric_prompt=(
                "Evaluate how well <hook> and <points> hold viewer attention from start to finish, "
                "including curiosity gaps, active momentum, and emotional/intensity shifts. "
                "Rate retention_interest_rating from 1 (flat/forgettable) to 5 (high retention)."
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

        if not isinstance(judge_output, EngagementJudgeOutput):
            return CriterionResult(
                criterion_id=self.meta.id,
                display_name=self.meta.display_name,
                category=self.meta.category,
                normalized_score=core_avg,
                status="degraded",
                executed_tiers=executed,
                skipped_tiers=dict(skipped_tiers),
                summary="Scored from audience address and rhythm variance (LLM unavailable).",
                metrics=metrics,
            )

        executed.append("llm")
        llm_score = likert_to_unit(judge_output.retention_interest_rating)
        metrics.extend(
            [
                MetricValue(
                    name="retention_interest_rating",
                    tier="llm",
                    raw_value=judge_output.retention_interest_rating,
                    normalized_score=llm_score,
                    unit="1-5",
                    details=judge_output.rationale,
                ),
                MetricValue(
                    name="has_curiosity_gap",
                    tier="llm",
                    raw_value=judge_output.has_curiosity_gap,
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
