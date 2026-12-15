"""Short-form vertical video script evaluation library."""

from __future__ import annotations

import logging

from script_reviewer.evaluators import EVALUATOR_REGISTRY, resolve_evaluators
from script_reviewer.exceptions import (
    ProviderConfigurationError,
    ScriptReviewerError,
    UnsupportedLanguageError,
)
from script_reviewer.ml import build_ml_backend, is_ml_available
from script_reviewer.models import (
    RUBRIC_VERSION,
    SCHEMA_VERSION,
    CriterionResult,
    EvaluationConfig,
    EvaluationReport,
    LLMCallTelemetry,
    LLMConfig,
    MetricValue,
    MLConfig,
    NLIScores,
    ScriptInput,
)
from script_reviewer.orchestrator import ScriptReviewer
from script_reviewer.providers import build_llm_provider, resolve_llm_config

logging.getLogger("script_reviewer").addHandler(logging.NullHandler())

__all__ = [
    "CriterionResult",
    "EVALUATOR_REGISTRY",
    "EvaluationConfig",
    "EvaluationReport",
    "LLMCallTelemetry",
    "LLMConfig",
    "MLConfig",
    "MetricValue",
    "NLIScores",
    "ProviderConfigurationError",
    "RUBRIC_VERSION",
    "SCHEMA_VERSION",
    "ScriptInput",
    "ScriptReviewer",
    "ScriptReviewerError",
    "UnsupportedLanguageError",
    "build_llm_provider",
    "build_ml_backend",
    "is_ml_available",
    "resolve_evaluators",
    "resolve_llm_config",
]
