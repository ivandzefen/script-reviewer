"""Criterion 8: Clarity evaluator."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from script_reviewer.context import EvalContext, tokenize_words
from script_reviewer.languages.en import (
    dale_chall_score,
    difficult_word_ratio,
    flesch_kincaid_grade,
    syllables_per_word,
)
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

_BREATH_SPLIT_RE = re.compile(r"[,;:!?—–\n]+|(?<!\d)\.(?!\d)|\s+-\s+")


class ClarityJudgeOutput(BaseModel):
    """Structured LLM-as-a-Judge output for Clarity."""

    comprehension_rating: int = Field(ge=1, le=5)
    rationale: str


class ClarityEvaluator:
    """Evaluates how immediately understandable the script is on a single listen."""

    meta = EvaluatorMeta(
        id="clarity",
        display_name="Clarity",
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
        sent_count = max(1, len(ctx.sentences))
        fk_grade = round(flesch_kincaid_grade(ctx.full_words, sent_count), 2)
        dc_score = round(dale_chall_score(ctx.full_words, sent_count), 2)
        diff_ratio = round(difficult_word_ratio(ctx.full_words), 4)
        syl_per_word = round(syllables_per_word(ctx.full_words), 2)

        breath_groups = [
            len(tokenize_words(chunk))
            for chunk in _BREATH_SPLIT_RE.split(ctx.full_text)
            if tokenize_words(chunk)
        ]
        max_breath = max(breath_groups, default=0)

        return [
            MetricValue(
                name="flesch_kincaid_grade",
                tier="core",
                raw_value=fk_grade,
                normalized_score=band_score(fk_grade, 4.0, 8.0, tolerance=4.0),
                unit="grade",
                details="Target grade band 4.0-8.0.",
            ),
            MetricValue(
                name="dale_chall_score",
                tier="core",
                raw_value=dc_score,
                normalized_score=upper_bound_score(dc_score, target=7.5, tolerance=3.5),
                unit="score",
                details="Target <= 7.5.",
            ),
            MetricValue(
                name="difficult_word_ratio",
                tier="core",
                raw_value=diff_ratio,
                normalized_score=upper_bound_score(diff_ratio, target=0.15, tolerance=0.15),
                unit="ratio",
                details="Share of non-numeric difficult words (target <= 0.15).",
            ),
            MetricValue(
                name="syllables_per_word",
                tier="core",
                raw_value=syl_per_word,
                normalized_score=upper_bound_score(syl_per_word, target=1.6, tolerance=0.6),
                unit="syllables",
                details="Target <= 1.6 syllables/word.",
            ),
            MetricValue(
                name="max_breath_group_words",
                tier="core",
                raw_value=max_breath,
                normalized_score=upper_bound_score(float(max_breath), target=20.0, tolerance=12.0),
                unit="words",
                details="Longest unpunctuated breath group (target <= 20 words).",
            ),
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
            output_model=ClarityJudgeOutput,
            rubric_prompt=(
                "Evaluate how immediately understandable <hook> and <points> are on a single "
                "spoken listen. Conversational sentence fragments are acceptable when they aid "
                "punchiness; penalize jargon, ambiguous referents, or dense phrasing. Rate "
                "comprehension_rating from 1 to 5."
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

        if not isinstance(judge_output, ClarityJudgeOutput):
            return CriterionResult(
                criterion_id=self.meta.id,
                display_name=self.meta.display_name,
                category=self.meta.category,
                normalized_score=core_avg,
                status="degraded",
                executed_tiers=executed,
                skipped_tiers=dict(skipped_tiers),
                summary="Scored from readability and breath-group metrics (LLM unavailable).",
                metrics=metrics,
            )

        executed.append("llm")
        llm_score = likert_to_unit(judge_output.comprehension_rating)
        final_score = (
            weighted_blend([(core_avg, 0.5), (llm_score, 0.5)])
            if core_avg is not None
            else llm_score
        )
        metrics.append(
            MetricValue(
                name="comprehension_rating",
                tier="llm",
                raw_value=judge_output.comprehension_rating,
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
