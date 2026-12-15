"""Criterion 2: Relevance evaluator (source-grounded salience)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from script_reviewer.context import EvalContext, tokenize_words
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
from script_reviewer.scoring import likert_to_unit, mean_or_none, upper_bound_score, weighted_blend


class RelevanceJudgeOutput(BaseModel):
    """Structured LLM-as-a-Judge output for Relevance."""

    salience_rating: int = Field(ge=1, le=5)
    filler_rating: int = Field(ge=1, le=5)
    rationale: str


class RelevanceEvaluator:
    """Evaluates whether the script preserves core source ideas while cutting filler."""

    meta = EvaluatorMeta(
        id="relevance",
        display_name="Relevance",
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

        script_content = {w for w in ctx.full_words if w not in STOPWORDS and len(w) > 2}
        source_content = {
            w for w in tokenize_words(script.source_text) if w not in STOPWORDS and len(w) > 2
        }
        overlap = (
            round(len(script_content & source_content) / len(script_content), 4)
            if script_content
            else 0.0
        )

        bigrams = [
            (ctx.full_words[i], ctx.full_words[i + 1]) for i in range(len(ctx.full_words) - 1)
        ]
        redundancy = (
            round(1.0 - (len(set(bigrams)) / len(bigrams)), 4) if bigrams else 0.0
        )

        return [
            MetricValue(
                name="source_content_overlap",
                tier="core",
                raw_value=overlap,
                normalized_score=None,
                unit="ratio",
                details="Share of script content words present in source_text.",
            ),
            MetricValue(
                name="bigram_redundancy_ratio",
                tier="core",
                raw_value=redundancy,
                normalized_score=None,
                unit="ratio",
                details="Share of repeated bigrams inside the script.",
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
            script.source_text is None
            or ctx.ml_backend is None
            or ctx.point_embeddings is None
            or ctx.source_chunk_embeddings is None
        ):
            return []

        covered = 0
        for chunk_vec in ctx.source_chunk_embeddings:
            best = max(
                (cosine_similarity(chunk_vec, p_vec) for p_vec in ctx.point_embeddings),
                default=0.0,
            )
            if best >= 0.55:
                covered += 1
        recall = round(covered / len(ctx.source_chunk_embeddings), 4)

        metrics: list[MetricValue] = [
            MetricValue(
                name="source_key_chunk_recall",
                tier="ml",
                raw_value=recall,
                normalized_score=recall,
                unit="ratio",
                details="Share of source_text chunks semantically covered (cosine >= 0.55).",
            )
        ]

        if len(ctx.point_embeddings) >= 2:
            pair_sims = [
                cosine_similarity(ctx.point_embeddings[i], ctx.point_embeddings[j])
                for i in range(len(ctx.point_embeddings))
                for j in range(i + 1, len(ctx.point_embeddings))
            ]
            avg_redundancy = round(sum(pair_sims) / len(pair_sims), 4)
            metrics.append(
                MetricValue(
                    name="semantic_redundancy",
                    tier="ml",
                    raw_value=avg_redundancy,
                    normalized_score=upper_bound_score(avg_redundancy, target=0.75, tolerance=0.25),
                    unit="cosine",
                    details="Mean pairwise cosine similarity across supporting points.",
                )
            )
        return metrics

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
            output_model=RelevanceJudgeOutput,
            rubric_prompt=(
                "Evaluate how well <hook> and <points> capture the most important ideas from "
                "<source_text> while cutting low-value filler. Rate salience_rating (1=misses "
                "core ideas, 5=captures all essential takeaways) and filler_rating (1=mostly "
                "filler/redundancy, 5=every line adds high-value information)."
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

        if not isinstance(judge_output, RelevanceJudgeOutput):
            if ml_avg is not None:
                return CriterionResult(
                    criterion_id=self.meta.id,
                    display_name=self.meta.display_name,
                    category=self.meta.category,
                    normalized_score=ml_avg,
                    status="degraded",
                    executed_tiers=executed,
                    skipped_tiers=dict(skipped_tiers),
                    summary="Scored from local ONNX source-chunk recall and semantic redundancy.",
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
                summary=f"Skipped relevance score ({reason}).",
                metrics=metrics,
            )

        executed.append("llm")
        salience_score = likert_to_unit(judge_output.salience_rating)
        filler_score = likert_to_unit(judge_output.filler_rating)
        llm_score = mean_or_none([salience_score, filler_score])
        assert llm_score is not None
        final_score = (
            weighted_blend([(ml_avg, 0.35), (llm_score, 0.65)])
            if ml_avg is not None
            else llm_score
        )
        metrics.extend(
            [
                MetricValue(
                    name="salience_rating",
                    tier="llm",
                    raw_value=judge_output.salience_rating,
                    normalized_score=salience_score,
                    unit="1-5",
                ),
                MetricValue(
                    name="filler_rating",
                    tier="llm",
                    raw_value=judge_output.filler_rating,
                    normalized_score=filler_score,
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
