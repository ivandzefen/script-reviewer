"""Main ScriptReviewer orchestrator exposing sync and async evaluation APIs."""

from __future__ import annotations

import asyncio

from script_reviewer.context import EvalContext
from script_reviewer.coordinator import JudgeCoordinator
from script_reviewer.evaluators import resolve_evaluators
from script_reviewer.ml import build_ml_backend
from script_reviewer.models import (
    CriterionResult,
    EvaluationConfig,
    EvaluationReport,
    JudgeSpec,
    LLMConfig,
    MetricValue,
    MLConfig,
    ScriptInput,
    Tier,
)
from script_reviewer.protocols import Evaluator, LLMProvider, MLBackend
from script_reviewer.providers import build_llm_provider
from script_reviewer.scoring import mean_or_none


class ScriptReviewer:
    """Coordinates independent evaluators, optional local ONNX ML, and two-pass LLM judging."""

    def __init__(
        self,
        *,
        config: EvaluationConfig | None = None,
        llm_config: LLMConfig | None = None,
        llm_provider: LLMProvider | None = None,
        llm_disabled_reason: str = "llm_unconfigured",
        ml_config: MLConfig | None = None,
        ml_backend: MLBackend | None = None,
        enable_ml: bool = True,
        require_ml: bool = False,
    ) -> None:
        self._config = config or EvaluationConfig()
        self._llm_config = llm_config
        self._llm_provider = llm_provider
        self._llm_disabled_reason = llm_disabled_reason
        self._ml_config = ml_config or MLConfig()
        self._ml_backend = ml_backend
        self._enable_ml = enable_ml
        self._require_ml = require_ml
        self._ml_resolved = ml_backend is not None

    def _get_provider(self) -> LLMProvider | None:
        if self._llm_provider is not None:
            return self._llm_provider
        if self._llm_config is not None:
            self._llm_provider = build_llm_provider(self._llm_config)
            return self._llm_provider
        return None

    def _get_ml_backend(self) -> tuple[MLBackend | None, str | None]:
        if not self._enable_ml:
            return None, "ml_disabled"
        if not self._ml_resolved:
            self._ml_backend = build_ml_backend(self._ml_config, strict=self._require_ml)
            self._ml_resolved = True
        if self._ml_backend is None:
            return None, "ml_not_installed"
        return self._ml_backend, None

    def _run_ml_sync(
        self,
        evaluators: list[Evaluator],
        script: ScriptInput,
        ctx: EvalContext,
    ) -> tuple[dict[str, list[MetricValue]], dict[str, str], list[str]]:
        ml_by_id: dict[str, list[MetricValue]] = {ev.meta.id: [] for ev in evaluators}
        ml_errors: dict[str, str] = {}
        warnings: list[str] = []
        if ctx.ml_backend is None:
            return ml_by_id, ml_errors, warnings

        for ev in evaluators:
            if not ev.meta.supports_ml:
                continue
            try:
                ml_by_id[ev.meta.id] = ev.evaluate_ml(script, ctx, self._config)
            except Exception as exc:
                ml_errors[ev.meta.id] = f"ml_error: {exc}"
                warnings.append(f"Local ML evaluation failed for '{ev.meta.id}': {exc}")
        return ml_by_id, ml_errors, warnings

    async def aevaluate(self, script: ScriptInput) -> EvaluationReport:
        """Evaluate a pre-split script asynchronously."""
        evaluators = resolve_evaluators(only=self._config.only, exclude=self._config.exclude)
        ml_backend, ml_skip_reason = self._get_ml_backend()
        ctx = EvalContext(script=script, ml_backend=ml_backend, ml_config=self._ml_config)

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

        ml_task = asyncio.to_thread(self._run_ml_sync, evaluators, script, ctx)
        if provider is not None and specs:
            coordinator = JudgeCoordinator(provider, self._config)
            (ml_by_id, ml_errors, ml_warnings), outcome = await asyncio.gather(
                ml_task,
                coordinator.run(script, specs),
            )
            judge_outputs = outcome.outputs
            judge_errors = outcome.errors
            telemetry = outcome.telemetry
            warnings = [*ml_warnings, *outcome.warnings]
        else:
            ml_by_id, ml_errors, ml_warnings = await ml_task
            judge_outputs = {}
            judge_errors = {}
            telemetry = []
            warnings = list(ml_warnings)

        criteria_results: dict[str, CriterionResult] = {}
        for ev in evaluators:
            cid = ev.meta.id
            skipped: dict[Tier, str] = {}
            if ev.meta.requires_source_text and script.source_text is None:
                skipped["core"] = "no_source_text"
                if ev.meta.supports_ml:
                    skipped["ml"] = "no_source_text"
                skipped["llm"] = "no_source_text"
            else:
                if ev.meta.supports_ml:
                    if ml_skip_reason is not None:
                        skipped["ml"] = ml_skip_reason
                    elif cid in ml_errors:
                        skipped["ml"] = ml_errors[cid]
                if provider is None:
                    skipped["llm"] = self._llm_disabled_reason
                elif cid in judge_errors:
                    skipped["llm"] = judge_errors[cid]

            local_metrics = [*core_by_id[cid], *ml_by_id[cid]]
            criteria_results[cid] = ev.combine(
                local_metrics,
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
