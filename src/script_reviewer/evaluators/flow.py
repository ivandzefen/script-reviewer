"""Criterion 5: Flow evaluator."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from script_reviewer.context import EvalContext
from script_reviewer.languages.en import DISCOURSE_MARKERS, STOPWORDS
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

_DISCOURSE_MARKER_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(marker) for marker in DISCOURSE_MARKERS) + r")\b",
    re.IGNORECASE,
)


class FlowJudgeOutput(BaseModel):
    """Structured LLM-as-a-Judge output for Flow."""

    logical_progression_rating: int = Field(ge=1, le=5)
    narrative_arc_rating: int = Field(ge=1, le=5)
    rationale: str


class FlowEvaluator:
    """Evaluates how smoothly and logically each point connects to the next."""

    meta = EvaluatorMeta(
        id="flow",
        display_name="Flow",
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
        del config
        metrics: list[MetricValue] = []

        if len(ctx.point_words) >= 2:
            jaccards: list[float] = []
            for idx in range(len(ctx.point_words) - 1):
                a = {w for w in ctx.point_words[idx] if w not in STOPWORDS and len(w) > 2}
                b = {w for w in ctx.point_words[idx + 1] if w not in STOPWORDS and len(w) > 2}
                union = a | b
                jaccards.append(len(a & b) / len(union) if union else 0.0)
            avg_jaccard = round(sum(jaccards) / len(jaccards), 4)
            metrics.append(
                MetricValue(
                    name="adjacent_point_jaccard",
                    tier="core",
                    raw_value=avg_jaccard,
                    normalized_score=band_score(avg_jaccard, 0.10, 0.45, tolerance=0.25),
                    unit="jaccard",
                    details="Mean non-stopword Jaccard continuity across adjacent points.",
                )
            )
        else:
            metrics.append(
                MetricValue(
                    name="adjacent_point_jaccard",
                    tier="core",
                    raw_value=None,
                    normalized_score=None,
                    details="insufficient_points (requires >= 2 supporting points).",
                )
            )

        normalized_points = [p.replace("’", "'") for p in script.points]
        marker_hits = sum(
            1 for point in normalized_points if _DISCOURSE_MARKER_RE.search(point) is not None
        )
        marker_ratio = round(marker_hits / len(normalized_points), 4)
        metrics.append(
            MetricValue(
                name="discourse_marker_ratio",
                tier="core",
                raw_value=marker_ratio,
                normalized_score=band_score(marker_ratio, 0.15, 0.60, tolerance=0.35),
                unit="ratio",
                details="Share of supporting points containing explicit transition markers.",
            )
        )
        return metrics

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
            output_model=FlowJudgeOutput,
            rubric_prompt=(
                "Evaluate how smoothly <hook> transitions into <points> and how logically each "
                "point connects to the next without abrupt jumps. Rate logical_progression_rating "
                "(1-5) and narrative_arc_rating (1-5)."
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

        if not isinstance(judge_output, FlowJudgeOutput):
            return CriterionResult(
                criterion_id=self.meta.id,
                display_name=self.meta.display_name,
                category=self.meta.category,
                normalized_score=core_avg,
                status="degraded",
                executed_tiers=executed,
                skipped_tiers=dict(skipped_tiers),
                summary="Scored from transition continuity heuristics (LLM unavailable).",
                metrics=metrics,
            )

        executed.append("llm")
        prog_score = likert_to_unit(judge_output.logical_progression_rating)
        arc_score = likert_to_unit(judge_output.narrative_arc_rating)
        llm_avg = mean_or_none([prog_score, arc_score])
        metrics.extend(
            [
                MetricValue(
                    name="logical_progression_rating",
                    tier="llm",
                    raw_value=judge_output.logical_progression_rating,
                    normalized_score=prog_score,
                    unit="1-5",
                ),
                MetricValue(
                    name="narrative_arc_rating",
                    tier="llm",
                    raw_value=judge_output.narrative_arc_rating,
                    normalized_score=arc_score,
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
