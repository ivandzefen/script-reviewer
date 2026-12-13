"""Main ScriptReviewer orchestrator exposing sync and async evaluation APIs."""

from __future__ import annotations

import asyncio

from script_reviewer.context import EvalContext
from script_reviewer.coordinator import JudgeCoordinator
from script_reviewer.evaluators import resolve_evaluators
from script_reviewer.models import (
    CriterionResult,
    EvaluationConfig,
    EvaluationReport,
    JudgeSpec,
    LLMConfig,
    ScriptInput,
    Tier,
)
from script_reviewer.protocols import LLMProvider
from script_reviewer.providers import build_llm_provider
from script_reviewer.scoring import mean_or_none


class ScriptReviewer:
    """Coordinates independent evaluators and two-pass LLM-as-a-Judge execution."""

    def __init__(
        self,
        *,
        config: EvaluationConfig | None = None,
        llm_config: LLMConfig | None = None,
        llm_provider: LLMProvider | None = None,
        llm_disabled_reason: str = "llm_unconfigured",
    ) -> None:
        self._config = config or EvaluationConfig()
        self._llm_config = llm_config
        self._llm_provider = llm_provider
        self._llm_disabled_reason = llm_disabled_reason

    def _get_provider(self) -> LLMProvider | None:
        if self._llm_provider is not None:
            return self._llm_provider
        if self._llm_config is not None:
            self._llm_provider = build_llm_provider(self._llm_config)
            return self._llm_provider
        return None

    async def aevaluate(self, script: ScriptInput) -> EvaluationReport:
        """Evaluate a pre-split script asynchronously."""
        evaluators = resolve_evaluators(only=self._config.only, exclude=self._config.exclude)
        ctx = EvalContext(script=script)

        core_by_id = {
            ev.meta.id: ev.evaluate_core(script, ctx, self._config) for ev in evaluators
        }

        provider = self._get_provider()
        specs: list[JudgeSpec] = []
        if provider is not None:
            for ev in evaluators:
                spec = ev.judge_spec(script, ctx, self._config)
                if spec is not None:
                    specs.append(spec)

        judge_outputs = {}
        judge_errors: dict[str, str] = {}
        telemetry = []
        warnings: list[str] = []

        if provider is not None and specs:
            coordinator = JudgeCoordinator(provider, self._config)
            outcome = await coordinator.run(script, specs)
            judge_outputs = outcome.outputs
            judge_errors = outcome.errors
            telemetry = outcome.telemetry
            warnings.extend(outcome.warnings)

        criteria_results: dict[str, CriterionResult] = {}
        for ev in evaluators:
            cid = ev.meta.id
            skipped: dict[Tier, str] = {}
            if ev.meta.requires_source_text and script.source_text is None:
                skipped["core"] = "no_source_text"
                skipped["llm"] = "no_source_text"
            elif provider is None:
                skipped["llm"] = self._llm_disabled_reason
            elif cid in judge_errors:
                skipped["llm"] = judge_errors[cid]

            criteria_results[cid] = ev.combine(
                core_by_id[cid],
                judge_outputs.get(cid),
                skipped,
                self._config,
            )

        scored = [
            res.normalized_score
            for res in criteria_results.values()
            if res.normalized_score is not None
        ]
        overall = mean_or_none(scored)

        return EvaluationReport(
            overall_score=overall,
            criteria=criteria_results,
            llm_telemetry=telemetry,
            warnings=warnings,
        )

    def evaluate(self, script: ScriptInput) -> EvaluationReport:
        """Synchronous wrapper around aevaluate()."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.aevaluate(script))
        raise RuntimeError(
            "ScriptReviewer.evaluate() cannot run inside an active event loop; "
            "use await reviewer.aevaluate() instead."
        )
