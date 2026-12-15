"""Criterion 10: Spoken Naturalness (Speakability) evaluator."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from script_reviewer.context import EvalContext, tokenize_words
from script_reviewer.languages.en import CONTRACTIONS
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
    lower_bound_score,
    mean_or_none,
    upper_bound_score,
)

_CLAUSE_SPLIT_RE = re.compile(
    r"[,.;:!?—–\n]+|\b(?:and|but|or|because|which|that|while|when)\b",
    re.IGNORECASE,
)
_SIBILANT_START_RE = re.compile(r"^(?:sh|ch|s|z)")
_DIGRAPH_RE = re.compile(r"(?:th|sh|ch|ph|wh|ck|ng|gh)")
_HEAVY_CLUSTER_RE = re.compile(r"[bcdfghjklmnpqrstvwxyz]{3,}")


def _has_heavy_cluster(word: str) -> bool:
    collapsed = _DIGRAPH_RE.sub("k", word.lower())
    return _HEAVY_CLUSTER_RE.search(collapsed) is not None


class SpokenNaturalnessJudgeOutput(BaseModel):
    """Structured LLM-as-a-Judge output for Spoken Naturalness."""

    conversational_tone_rating: int = Field(ge=1, le=5)
    rationale: str


class SpokenNaturalnessEvaluator:
    """Evaluates how natural the script sounds when read aloud."""

    meta = EvaluatorMeta(
        id="spoken_naturalness",
        display_name="Spoken Naturalness",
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
        contraction_hits = sum(1 for w in ctx.full_words if w in CONTRACTIONS)
        contraction_per_100w = (
            round((contraction_hits / total_words) * 100.0, 2) if total_words else 0.0
        )

        clause_lengths = [
            len(tokenize_words(c))
            for c in _CLAUSE_SPLIT_RE.split(ctx.full_text)
            if tokenize_words(c)
        ]
        avg_clause = round(sum(clause_lengths) / len(clause_lengths), 2) if clause_lengths else 0.0

        twister_pairs = 0
        for idx in range(len(ctx.full_words) - 1):
            w1, w2 = ctx.full_words[idx], ctx.full_words[idx + 1]
            same_sibilant = bool(_SIBILANT_START_RE.match(w1) and _SIBILANT_START_RE.match(w2))
            heavy_cluster = _has_heavy_cluster(w1) and _has_heavy_cluster(w2)
            if same_sibilant or heavy_cluster:
                twister_pairs += 1
        twister_density = round((twister_pairs / total_words) * 100.0, 2) if total_words else 0.0

        return [
            MetricValue(
                name="contraction_per_100w",
                tier="core",
                raw_value=contraction_per_100w,
                normalized_score=lower_bound_score(contraction_per_100w, target=1.5, tolerance=1.5),
                unit="per_100_words",
                details="Frequency of spoken contractions.",
            ),
            MetricValue(
                name="avg_clause_words",
                tier="core",
                raw_value=avg_clause,
                normalized_score=band_score(avg_clause, 6.0, 14.0, tolerance=8.0),
                unit="words",
                details="Average words per spoken clause (target 6-14).",
            ),
            MetricValue(
                name="tongue_twister_density",
                tier="core",
                raw_value=twister_density,
                normalized_score=upper_bound_score(twister_density, target=2.0, tolerance=4.0),
                unit="per_100_words",
                details="Adjacent sibilant or heavy consonant-cluster pairs per 100 words.",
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
            output_model=SpokenNaturalnessJudgeOutput,
            rubric_prompt=(
                "Evaluate how natural <hook> and <points> sound when read aloud by a creator "
                "rather than read silently as an essay. Check for stiff phrasing, deeply nested "
                "clauses, or tongue-twisters. Rate conversational_tone_rating from 1 to 5."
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

        if not isinstance(judge_output, SpokenNaturalnessJudgeOutput):
            return CriterionResult(
                criterion_id=self.meta.id,
                display_name=self.meta.display_name,
                category=self.meta.category,
                normalized_score=core_avg,
                status="degraded",
                executed_tiers=executed,
                skipped_tiers=dict(skipped_tiers),
                summary=(
                    "Scored from contraction, clause, and cluster heuristics (LLM unavailable)."
                ),
                metrics=metrics,
            )

        executed.append("llm")
        llm_score = likert_to_unit(judge_output.conversational_tone_rating)
        metrics.append(
            MetricValue(
                name="conversational_tone_rating",
                tier="llm",
                raw_value=judge_output.conversational_tone_rating,
                normalized_score=llm_score,
                unit="1-5",
                details=judge_output.rationale,
            )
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
