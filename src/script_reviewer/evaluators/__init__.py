"""Declarative registry of all 11 independent short-video script evaluators."""

from __future__ import annotations

from script_reviewer.evaluators.accuracy import AccuracyEvaluator
from script_reviewer.evaluators.clarity import ClarityEvaluator
from script_reviewer.evaluators.ending_loop import EndingLoopEvaluator
from script_reviewer.evaluators.engagement import EngagementEvaluator
from script_reviewer.evaluators.flow import FlowEvaluator
from script_reviewer.evaluators.hook_effectiveness import HookEffectivenessEvaluator
from script_reviewer.evaluators.pacing import PacingEvaluator
from script_reviewer.evaluators.payoff import PayoffEvaluator
from script_reviewer.evaluators.relevance import RelevanceEvaluator
from script_reviewer.evaluators.spoken_naturalness import SpokenNaturalnessEvaluator
from script_reviewer.evaluators.visualizability import VisualizabilityEvaluator
from script_reviewer.protocols import Evaluator

_ALL_EVALUATORS: tuple[Evaluator, ...] = (
    AccuracyEvaluator(),
    RelevanceEvaluator(),
    HookEffectivenessEvaluator(),
    PayoffEvaluator(),
    FlowEvaluator(),
    EngagementEvaluator(),
    EndingLoopEvaluator(),
    ClarityEvaluator(),
    PacingEvaluator(),
    SpokenNaturalnessEvaluator(),
    VisualizabilityEvaluator(),
)

EVALUATOR_REGISTRY: dict[str, Evaluator] = {
    evaluator.meta.id: evaluator for evaluator in _ALL_EVALUATORS
}


def resolve_evaluators(
    only: list[str] | None = None,
    exclude: list[str] | None = None,
) -> list[Evaluator]:
    """Resolve active evaluators from optional include/exclude ID lists."""
    known = set(EVALUATOR_REGISTRY)
    if only is not None:
        unknown_only = sorted(set(only) - known)
        if unknown_only:
            raise ValueError(
                f"Unknown evaluator ID(s) in only: {unknown_only}. Valid IDs: {sorted(known)}"
            )
        selected_ids = list(dict.fromkeys(only))
    else:
        selected_ids = list(EVALUATOR_REGISTRY)

    if exclude:
        unknown_exc = sorted(set(exclude) - known)
        if unknown_exc:
            raise ValueError(
                f"Unknown evaluator ID(s) in exclude: {unknown_exc}. Valid IDs: {sorted(known)}"
            )
        excluded_set = set(exclude)
        selected_ids = [cid for cid in selected_ids if cid not in excluded_set]

    return [EVALUATOR_REGISTRY[cid] for cid in selected_ids]
