"""Structural protocols for LLM providers, local ML backends, and independent evaluators."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol, TypeVar

from pydantic import BaseModel

if TYPE_CHECKING:
    from script_reviewer.context import EvalContext
    from script_reviewer.models import (
        CriterionResult,
        EvaluationConfig,
        EvaluatorMeta,
        JudgeSpec,
        LLMCallTelemetry,
        MetricValue,
        NLIScores,
        ScriptInput,
        Tier,
    )

TModel = TypeVar("TModel", bound=BaseModel)


class LLMProvider(Protocol):
    """Narrow async protocol for structured LLM completions."""

    async def complete_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        *,
        pass_name: str = "judge",
    ) -> tuple[TModel, LLMCallTelemetry]:
        """Execute a structured-output completion and return parsed model + telemetry."""
        ...


class MLBackend(Protocol):
    """Narrow protocol for optional local ONNX embeddings and NLI entailment."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return dense embedding vectors for each input text."""
        ...

    def nli_score(self, premise: str, hypothesis: str) -> NLIScores:
        """Compute entailment, neutral, and contradiction probabilities."""
        ...


class Evaluator(Protocol):
    """Stateless protocol implemented by every criterion evaluator."""

    @property
    def meta(self) -> EvaluatorMeta:
        """Static metadata for this criterion."""
        ...

    def evaluate_core(
        self,
        script: ScriptInput,
        ctx: EvalContext,
        config: EvaluationConfig,
    ) -> list[MetricValue]:
        """Compute pure-Python deterministic metrics."""
        ...

    def evaluate_ml(
        self,
        script: ScriptInput,
        ctx: EvalContext,
        config: EvaluationConfig,
    ) -> list[MetricValue]:
        """Compute optional local ML metrics when ctx.ml_backend is configured."""
        ...

    def judge_spec(
        self,
        script: ScriptInput,
        ctx: EvalContext,
        config: EvaluationConfig,
    ) -> JudgeSpec | None:
        """Return declarative LLM-as-a-Judge rubric and output schema."""
        ...

    def combine(
        self,
        core_metrics: list[MetricValue],
        judge_output: BaseModel | None,
        skipped_tiers: dict[Tier, str],
        config: EvaluationConfig,
    ) -> CriterionResult:
        """Combine local (core + ml) and judge outputs into a normalized CriterionResult."""
        ...
