"""Criterion 2: Relevance evaluator (source-grounded salience)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from script_reviewer.context import EvalContext, tokenize_words
from script_reviewer.languages.en import STOPWORDS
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
        executed: list[Tier] = ["core"] if core_metrics else []
        metrics = list(core_metrics)

        if not isinstance(judge_output, RelevanceJudgeOutput):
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
        score = mean_or_none([salience_score, filler_score])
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
            normalized_score=score,
            status="complete",
            executed_tiers=executed,
            skipped_tiers=dict(skipped_tiers),
            summary=judge_output.rationale,
            metrics=metrics,
        )
