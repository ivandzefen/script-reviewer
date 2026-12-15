"""Criterion 3: Hook Effectiveness evaluator."""

from __future__ import annotations

from typing import Literal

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
from script_reviewer.scoring import likert_to_unit, mean_or_none, upper_bound_score, weighted_blend

HookPattern = Literal[
    "question",
    "bold_claim",
    "contrarian",
    "curiosity_gap",
    "pattern_interrupt",
    "other",
]

_HOOK_HYPOTHESES: tuple[tuple[str, str], ...] = (
    ("question", "This opening line asks the viewer a direct question."),
    ("bold_claim", "This opening line makes a bold or surprising claim."),
    ("contrarian", "This opening line challenges common wisdom with a contrarian take."),
    ("curiosity_gap", "This opening line creates a curiosity gap to keep viewers watching."),
    ("pattern_interrupt", "This opening line stops the viewer with a pattern interrupt."),
)


class HookJudgeOutput(BaseModel):
    """Structured LLM-as-a-Judge output for Hook Effectiveness."""

    scroll_stop_rating: int = Field(ge=1, le=5)
    novelty_specificity_rating: int = Field(ge=1, le=5)
    hook_pattern: HookPattern
    rationale: str


class HookEffectivenessEvaluator:
    """Evaluates how effectively the opening hook stops the scroll in 1-3 seconds."""

    meta = EvaluatorMeta(
        id="hook_effectiveness",
        display_name="Hook Effectiveness",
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
        word_count = len(ctx.hook_words)
        midpoint_wpm = (config.wpm_range[0] + config.wpm_range[1]) / 2.0
        time_to_hook_s = round((word_count / midpoint_wpm) * 60.0, 2)
        is_question = script.hook.endswith("?")

        wc_score = upper_bound_score(float(word_count), target=15.0, tolerance=10.0)
        time_score = upper_bound_score(time_to_hook_s, target=3.0, tolerance=3.0)

        return [
            MetricValue(
                name="hook_word_count",
                tier="core",
                raw_value=word_count,
                normalized_score=wc_score,
                unit="words",
                details="Target <= 15 words.",
            ),
            MetricValue(
                name="time_to_hook_s",
                tier="core",
                raw_value=time_to_hook_s,
                normalized_score=time_score,
                unit="seconds",
                details=f"Estimated at {midpoint_wpm:.0f} WPM (target <= 3.0s).",
            ),
            MetricValue(
                name="is_question_hook",
                tier="core",
                raw_value=is_question,
                normalized_score=None,
                details="Diagnostic check for question-style hook.",
            ),
        ]

    def evaluate_ml(
        self,
        script: ScriptInput,
        ctx: EvalContext,
        config: EvaluationConfig,
    ) -> list[MetricValue]:
        del config
        if ctx.ml_backend is None:
            return []
        best_label = "other"
        best_conf = 0.0
        for label, hypothesis in _HOOK_HYPOTHESES:
            nli = ctx.ml_backend.nli_score(script.hook, hypothesis)
            if nli.entailment > best_conf:
                best_conf = nli.entailment
                best_label = label
        return [
            MetricValue(
                name="zero_shot_hook_pattern",
                tier="ml",
                raw_value=best_label,
                normalized_score=None,
                details=f"Zero-shot NLI hook pattern classification (entailment={best_conf:.2f}).",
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
            output_model=HookJudgeOutput,
            rubric_prompt=(
                "Evaluate <hook> as the opening 1-3 seconds of a vertical short video. "
                "Rate scroll_stop_rating (1=generic/boring, 5=immediately grabs attention), "
                "novelty_specificity_rating (1=vague cliché, 5=specific and fresh), and "
                "classify hook_pattern."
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

        if not isinstance(judge_output, HookJudgeOutput):
            return CriterionResult(
                criterion_id=self.meta.id,
                display_name=self.meta.display_name,
                category=self.meta.category,
                normalized_score=core_avg,
                status="degraded",
                executed_tiers=executed,
                skipped_tiers=dict(skipped_tiers),
                summary="Scored from hook length and time-to-hook heuristics (LLM unavailable).",
                metrics=metrics,
            )

        executed.append("llm")
        scroll_score = likert_to_unit(judge_output.scroll_stop_rating)
        novelty_score = likert_to_unit(judge_output.novelty_specificity_rating)
        llm_avg = mean_or_none([scroll_score, novelty_score])
        assert llm_avg is not None

        final_score = (
            weighted_blend([(core_avg, 0.5), (llm_avg, 0.5)]) if core_avg is not None else llm_avg
        )
        metrics.extend(
            [
                MetricValue(
                    name="scroll_stop_rating",
                    tier="llm",
                    raw_value=judge_output.scroll_stop_rating,
                    normalized_score=scroll_score,
                    unit="1-5",
                ),
                MetricValue(
                    name="novelty_specificity_rating",
                    tier="llm",
                    raw_value=judge_output.novelty_specificity_rating,
                    normalized_score=novelty_score,
                    unit="1-5",
                ),
                MetricValue(
                    name="hook_pattern",
                    tier="llm",
                    raw_value=judge_output.hook_pattern,
                    normalized_score=None,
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
