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
from script_reviewer.scoring import clamp01, likert_to_unit, mean_or_none, weighted_blend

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
        supports_ml=True,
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

    def evaluate_ml(
        self,
        script: ScriptInput,
        ctx: EvalContext,
        config: EvaluationConfig,
    ) -> list[MetricValue]:
        del config
        if (
            script.source_text is None
            or ctx.ml_backend is None
            or ctx.point_embeddings is None
            or not ctx.source_chunks
        ):
            return []

        top_sims: list[float] = []
        entailment_scores: list[float] = []
        for point_text, point_vec in zip(script.points, ctx.point_embeddings, strict=True):
            top_chunks = ctx.top_source_chunks(point_vec)
            if not top_chunks:
                continue
            top_sims.append(top_chunks[0][1])
            premise = " ".join(chunk for chunk, _ in top_chunks)
            nli = ctx.ml_backend.nli_score(premise, point_text)
            # Map (entailment - contradiction) in [-1, 1] -> [0, 1]
            entailment_scores.append(clamp01((nli.entailment - nli.contradiction + 1.0) / 2.0))

        mean_sim = round(sum(top_sims) / len(top_sims), 4) if top_sims else 0.0
        mean_nli = mean_or_none(entailment_scores)
        return [
            MetricValue(
                name="source_semantic_similarity",
                tier="ml",
                raw_value=mean_sim,
                normalized_score=None,
                unit="cosine",
                details="Diagnostic baseline only; paired with NLI entailment.",
            ),
            MetricValue(
                name="nli_entailment_score",
                tier="ml",
                raw_value=round(mean_nli, 4) if mean_nli is not None else None,
                normalized_score=mean_nli,
                unit="score",
                details="Mean NLI entailment over top-k retrieved source_text chunks.",
            ),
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
        metrics = list(core_metrics)
        executed: list[Tier] = []
        if any(m.tier == "core" for m in metrics):
            executed.append("core")
        ml_scores = [
            m.normalized_score
            for m in metrics
            if m.tier == "ml" and m.normalized_score is not None
        ]
        ml_avg = mean_or_none(ml_scores)
        if any(m.tier == "ml" for m in metrics):
            executed.append("ml")

        if not isinstance(judge_output, AccuracyJudgeOutput):
            if ml_avg is not None:
                return CriterionResult(
                    criterion_id=self.meta.id,
                    display_name=self.meta.display_name,
                    category=self.meta.category,
                    normalized_score=ml_avg,
                    status="degraded",
                    executed_tiers=executed,
                    skipped_tiers=dict(skipped_tiers),
                    summary="Scored from local ONNX NLI entailment against chunked source_text.",
                    metrics=metrics,
                )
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
        llm_score = likert_to_unit(judge_output.fidelity_rating)
        final_score = (
            weighted_blend([(ml_avg, 0.35), (llm_score, 0.65)])
            if ml_avg is not None
            else llm_score
        )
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
                    normalized_score=llm_score,
                    unit="1-5",
                    details=judge_output.rationale,
                ),
            ]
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
