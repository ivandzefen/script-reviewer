"""Criterion 4: Payoff evaluator."""

from __future__ import annotations

from pydantic import BaseModel, Field

from script_reviewer.context import EvalContext
from script_reviewer.languages.en import STOPWORDS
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
from script_reviewer.scoring import (
    clamp01,
    likert_to_unit,
    lower_bound_score,
    mean_or_none,
    weighted_blend,
)


class PayoffJudgeOutput(BaseModel):
    """Structured LLM-as-a-Judge output for Payoff."""

    promise_resolved: bool
    payoff_rating: int = Field(ge=1, le=5)
    rationale: str


class PayoffEvaluator:
    """Evaluates whether supporting points fulfill the hook's promise or question."""

    meta = EvaluatorMeta(
        id="payoff",
        display_name="Payoff",
        category="narrative",
        requires_source_text=False,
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
        hook_has_question = "?" in script.hook
        hook_terms = {w for w in ctx.hook_words if w not in STOPWORDS and len(w) > 2}
        body_terms = {
            w for p_words in ctx.point_words for w in p_words if w not in STOPWORDS and len(w) > 2
        }
        overlap = (
            round(len(hook_terms & body_terms) / len(hook_terms), 4) if hook_terms else 0.0
        )
        return [
            MetricValue(
                name="hook_has_question",
                tier="core",
                raw_value=hook_has_question,
                normalized_score=None,
            ),
            MetricValue(
                name="hook_body_lexical_overlap",
                tier="core",
                raw_value=overlap,
                normalized_score=None,
                unit="ratio",
                details="Diagnostic lexical overlap between hook and supporting points.",
            ),
        ]

    def evaluate_ml(
        self,
        script: ScriptInput,
        ctx: EvalContext,
        config: EvaluationConfig,
    ) -> list[MetricValue]:
        del config
        if (
            ctx.ml_backend is None
            or ctx.hook_embedding is None
            or ctx.point_embeddings is None
        ):
            return []

        max_sim = round(
            max(
                (cosine_similarity(ctx.hook_embedding, p_vec) for p_vec in ctx.point_embeddings),
                default=0.0,
            ),
            4,
        )
        body_text = " ".join(script.points)
        nli = ctx.ml_backend.nli_score(
            body_text,
            f"This directly answers or delivers on: {script.hook}",
        )
        nli_score = clamp01((nli.entailment - nli.contradiction + 1.0) / 2.0)

        return [
            MetricValue(
                name="hook_body_semantic_alignment",
                tier="ml",
                raw_value=max_sim,
                normalized_score=lower_bound_score(max_sim, target=0.55, tolerance=0.35),
                unit="cosine",
                details="Max cosine similarity between hook and supporting points.",
            ),
            MetricValue(
                name="hook_payoff_nli_entailment",
                tier="ml",
                raw_value=round(nli_score, 4),
                normalized_score=nli_score,
                unit="score",
                details="Local NLI check of whether points deliver on the hook.",
            ),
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
            output_model=PayoffJudgeOutput,
            rubric_prompt=(
                "Check whether <points> completely answer or deliver on the question or promise "
                "set up in <hook>. Set promise_resolved to true only if the hook is directly "
                "fulfilled, and rate payoff_rating from 1 (clickbait/unanswered) to 5 "
                "(completely satisfying delivery)."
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

        if not isinstance(judge_output, PayoffJudgeOutput):
            if ml_avg is not None:
                return CriterionResult(
                    criterion_id=self.meta.id,
                    display_name=self.meta.display_name,
                    category=self.meta.category,
                    normalized_score=ml_avg,
                    status="degraded",
                    executed_tiers=executed,
                    skipped_tiers=dict(skipped_tiers),
                    summary="Scored from local ONNX hook-to-body alignment and NLI entailment.",
                    metrics=metrics,
                )
            reason = skipped_tiers.get("llm") or "llm_unconfigured"
            return CriterionResult(
                criterion_id=self.meta.id,
                display_name=self.meta.display_name,
                category=self.meta.category,
                normalized_score=None,
                status="skipped",
                executed_tiers=executed,
                skipped_tiers=dict(skipped_tiers),
                summary=f"Skipped payoff score ({reason}).",
                metrics=metrics,
            )

        executed.append("llm")
        llm_score = likert_to_unit(judge_output.payoff_rating)
        final_score = (
            weighted_blend([(ml_avg, 0.35), (llm_score, 0.65)])
            if ml_avg is not None
            else llm_score
        )
        metrics.extend(
            [
                MetricValue(
                    name="promise_resolved",
                    tier="llm",
                    raw_value=judge_output.promise_resolved,
                    normalized_score=None,
                ),
                MetricValue(
                    name="payoff_rating",
                    tier="llm",
                    raw_value=judge_output.payoff_rating,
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
