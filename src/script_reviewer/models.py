"""Pydantic v2 data contracts for script-reviewer."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    computed_field,
    field_validator,
    model_validator,
)

from script_reviewer.languages import validate_language

SCHEMA_VERSION = "1.1.0"
RUBRIC_VERSION = "1.0.0"

Tier = Literal["core", "ml", "llm"]
CriterionCategory = Literal["fidelity", "narrative", "production"]
CriterionStatus = Literal["complete", "degraded", "skipped"]
ProviderName = Literal["openai", "anthropic", "google", "openai_compatible"]
StructuredOutputMode = Literal["auto", "native", "tool", "prompted"]
JudgeGroup = Literal["source_grounded", "script_craft"]
OverflowPolicy = Literal["truncate", "fail"]


def _get_package_version() -> str:
    try:
        return version("script-reviewer")
    except PackageNotFoundError:
        return "0.2.0"


class NLIScores(BaseModel):
    """Probability distribution returned by an NLI entailment model."""

    model_config = ConfigDict(frozen=True)

    entailment: float = Field(ge=0.0, le=1.0)
    neutral: float = Field(ge=0.0, le=1.0)
    contradiction: float = Field(ge=0.0, le=1.0)


class MLConfig(BaseModel):
    """Configuration for the optional local ONNX ML tier."""

    model_config = ConfigDict(frozen=True)

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    nli_model: str = "Xenova/nli-deberta-v3-small"
    cache_dir: str | None = None
    chunk_size_words: int = Field(default=120, gt=0)
    chunk_overlap_words: int = Field(default=20, ge=0)
    top_k_chunks: int = Field(default=3, gt=0)

    @model_validator(mode="after")
    def _validate_chunking(self) -> MLConfig:
        if self.chunk_overlap_words >= self.chunk_size_words:
            raise ValueError("chunk_overlap_words must be strictly less than chunk_size_words")
        return self


class ScriptInput(BaseModel):
    """Pre-split short-form video script input."""

    model_config = ConfigDict(frozen=True)

    hook: str
    points: list[str] = Field(min_length=1)
    source_text: str | None = None
    language: str = "en"

    @field_validator("hook")
    @classmethod
    def _validate_hook(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("hook must be non-empty")
        return stripped

    @field_validator("points")
    @classmethod
    def _validate_points(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value]
        if any(not item for item in cleaned):
            raise ValueError("every point in points must be non-empty")
        return cleaned

    @field_validator("source_text")
    @classmethod
    def _normalize_source_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped if stripped else None

    @field_validator("language")
    @classmethod
    def _validate_language(cls, value: str) -> str:
        return validate_language(value)


class EvaluationConfig(BaseModel):
    """Runtime configuration for script evaluation."""

    model_config = ConfigDict(frozen=True)

    target_duration_seconds: tuple[float, float] = (30.0, 45.0)
    wpm_range: tuple[float, float] = (130.0, 160.0)
    only: list[str] | None = None
    exclude: list[str] = Field(default_factory=list)
    max_source_text_tokens: int = Field(default=32_000, gt=0)
    source_text_overflow: OverflowPolicy = "truncate"

    @model_validator(mode="after")
    def _validate_ranges(self) -> EvaluationConfig:
        min_dur, max_dur = self.target_duration_seconds
        if min_dur <= 0 or max_dur <= 0 or min_dur > max_dur:
            raise ValueError("target_duration_seconds must satisfy 0 < min <= max")
        min_wpm, max_wpm = self.wpm_range
        if min_wpm <= 0 or max_wpm <= 0 or min_wpm > max_wpm:
            raise ValueError("wpm_range must satisfy 0 < min <= max")
        return self


class LLMConfig(BaseModel):
    """API-backed LLM provider configuration."""

    model_config = ConfigDict(frozen=True)

    provider: ProviderName
    model: str = Field(min_length=1)
    api_key: SecretStr | None = None
    base_url: str | None = None
    structured_output_mode: StructuredOutputMode = "auto"
    timeout_seconds: float = Field(default=45.0, gt=0)
    max_retries: int = Field(default=2, ge=0)
    max_tokens: int = Field(default=2048, gt=0)
    temperature: float | None = Field(default=0.0, ge=0.0, le=2.0)

    @model_validator(mode="after")
    def _validate_openai_compatible(self) -> LLMConfig:
        if self.provider == "openai_compatible" and not (self.base_url and self.base_url.strip()):
            raise ValueError("base_url is required when provider='openai_compatible'")
        return self


class MetricValue(BaseModel):
    """Single raw or normalized metric produced by an evaluator."""

    model_config = ConfigDict(frozen=True)

    name: str
    tier: Tier
    raw_value: float | int | str | bool | list[str] | None
    normalized_score: float | None = Field(default=None, ge=0.0, le=1.0)
    unit: str | None = None
    details: str | None = None


class CriterionResult(BaseModel):
    """Evaluation result for one of the 11 criteria."""

    model_config = ConfigDict(frozen=True)

    criterion_id: str
    display_name: str
    category: CriterionCategory
    normalized_score: float | None = Field(default=None, ge=0.0, le=1.0)
    status: CriterionStatus
    executed_tiers: list[Tier] = Field(default_factory=list)
    skipped_tiers: dict[Tier, str] = Field(default_factory=dict)
    summary: str
    metrics: list[MetricValue] = Field(default_factory=list)


class LLMCallTelemetry(BaseModel):
    """Operational telemetry recorded for each LLM pass."""

    model_config = ConfigDict(frozen=True)

    pass_name: str
    provider: str
    model: str
    latency_ms: float = Field(ge=0.0)
    input_tokens: int | None = None
    output_tokens: int | None = None
    retries: int = Field(default=0, ge=0)
    salvaged_criteria: list[str] = Field(default_factory=list)
    error: str | None = None


class EvaluationReport(BaseModel):
    """Top-level evaluation report returned by both Python API and CLI."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = SCHEMA_VERSION
    package_version: str = Field(default_factory=_get_package_version)
    rubric_version: str = RUBRIC_VERSION
    overall_score: float | None = Field(default=None, ge=0.0, le=1.0)
    criteria: dict[str, CriterionResult]
    llm_telemetry: list[LLMCallTelemetry] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def evaluated_count(self) -> int:
        return sum(1 for item in self.criteria.values() if item.status != "skipped")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def skipped_count(self) -> int:
        return sum(1 for item in self.criteria.values() if item.status == "skipped")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def degraded_count(self) -> int:
        return sum(1 for item in self.criteria.values() if item.status == "degraded")


class EvaluatorMeta(BaseModel):
    """Static metadata describing an independent evaluator."""

    model_config = ConfigDict(frozen=True)

    id: str
    display_name: str
    category: CriterionCategory
    requires_source_text: bool = False
    requires_llm_for_score: bool = False
    supports_ml: bool = False


class JudgeSpec(BaseModel):
    """Declarative LLM-as-a-Judge specification returned by an evaluator."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    criterion_id: str
    group: JudgeGroup
    rubric_prompt: str
    output_model: type[BaseModel]
    requires_source_text: bool = False
