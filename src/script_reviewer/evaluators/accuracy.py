"""Criterion 1: Accuracy evaluator (source-grounded fidelity)."""

from __future__ import annotations

import re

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
from script_reviewer.scoring import likert_to_unit

_NUM_DATE_RE = re.compile(r"(?<!\w)\d+(?:[.,]\d+)?%?(?!\w)")


class AccuracyJudgeOutput(BaseModel):
    """Structured LLM-as-a-Judge output for Accuracy."""

    claims: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    fidelity_rating: int = Field(ge=1, le=5)
    rationale: str


def _extract_numbers(text: str) -> set[str]:
    return {match.group(0).replace(",", "") for match in _NUM_DATE_RE.finditer(text)}


class AccuracyEvaluator:
    """Evaluates factual fidelity of the script against source_text."""

    meta = EvaluatorMeta(
        id="accuracy",
        display_name="Accuracy",
        category="fidelity",
        requires_source_text=True,
        requires_llm_for_score=True,
    )

    def evaluate_core(
        self,
        script: ScriptInput,
        ctx: EvalContext,
        config: EvaluationConfig,
    ) -> list[MetricValue]:
        del config
        if script.source_text is None:
            return []
        script_nums = _extract_numbers(ctx.full_text)
        source_nums = _extract_numbers(script.source_text)
        if not script_nums:
            overlap: float | None = 1.0
            details = "No numeric values or dates in script."
        else:
            matched = script_nums & source_nums
            overlap = round(len(matched) / len(script_nums), 4)
            unmatched = sorted(script_nums - source_nums)
            details = (
                "All script numbers/dates appear in source_text."
                if not unmatched
                else f"Numbers/dates not found verbatim in source_text: {unmatched}"
            )
        return [
            MetricValue(
                name="number_date_overlap_ratio",
                tier="core",
                raw_value=overlap,
                normalized_score=None,
                unit="ratio",
                details=details,
            )
        ]

    def judge_spec(
        self,
        script: ScriptInput,
        ctx: EvalContext,
        config: EvaluationConfig,
    ) -> JudgeSpec | None:
        del ctx, config
        if script.source_text is None:
            return None
        return JudgeSpec(
            criterion_id=self.meta.id,
            group="source_grounded",
            requires_source_text=True,
            output_model=AccuracyJudgeOutput,
            rubric_prompt=(
                "Extract atomic factual claims made in <hook> and <points> and verify each "
                "against <source_text>. List any unsupported, contradicted, or distorted claims "
                "(including negation flips or number errors) in unsupported_claims. Rate overall "
                "factual fidelity from 1 (major hallucinations/errors) to 5 (completely faithful)."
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
        executed: list[Tier] = ["core"] if core_metrics else []
        metrics = list(core_metrics)

        if not isinstance(judge_output, AccuracyJudgeOutput):
            reason = skipped_tiers.get("llm") or skipped_tiers.get("core") or "llm_unconfigured"
            return CriterionResult(
                criterion_id=self.meta.id,
                display_name=self.meta.display_name,
                category=self.meta.category,
                normalized_score=None,
                status="skipped",
                executed_tiers=executed,
                skipped_tiers=dict(skipped_tiers),
                summary=f"Skipped accuracy score ({reason}).",
                metrics=metrics,
            )

        executed.append("llm")
        score = likert_to_unit(judge_output.fidelity_rating)
        metrics.extend(
            [
                MetricValue(
                    name="atomic_claims",
                    tier="llm",
                    raw_value=judge_output.claims,
                    normalized_score=None,
                ),
                MetricValue(
                    name="unsupported_claims",
                    tier="llm",
                    raw_value=judge_output.unsupported_claims,
                    normalized_score=None,
                ),
                MetricValue(
                    name="fidelity_rating",
                    tier="llm",
                    raw_value=judge_output.fidelity_rating,
                    normalized_score=score,
                    unit="1-5",
                    details=judge_output.rationale,
                ),
            ]
        )
        return CriterionResult(
            criterion_id=self.meta.id,
            display_name=self.meta.display_name,
            category=self.meta.category,
            normalized_score=score,
            status="complete",
            executed_tiers=executed,
            skipped_tiers=dict(skipped_tiers),
            summary=judge_output.rationale,
            metrics=metrics,
        )
