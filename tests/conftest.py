"""Shared pytest fixtures and offline FakeLLMProvider."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

import pytest
from pydantic import BaseModel

from script_reviewer.models import LLMCallTelemetry, NLIScores, ScriptInput

TModel = TypeVar("TModel", bound=BaseModel)


@dataclass
class RecordedLLMCall:
    """Captured prompt and response schema from FakeLLMProvider."""

    pass_name: str
    system_prompt: str
    user_prompt: str
    response_model: type[BaseModel]


@dataclass
class FakeLLMProvider:
    """Deterministic offline LLMProvider for unit and integration tests."""

    payload_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    fail_passes: dict[str, Exception] = field(default_factory=dict)
    calls: list[RecordedLLMCall] = field(default_factory=list)
    provider_name: str = "fake"
    model_name: str = "fake-judge-v1"

    async def complete_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        *,
        pass_name: str = "judge",
    ) -> tuple[TModel, LLMCallTelemetry]:
        self.calls.append(
            RecordedLLMCall(
                pass_name=pass_name,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=response_model,
            )
        )
        if pass_name in self.fail_passes:
            raise self.fail_passes[pass_name]

        built: dict[str, Any] = {}
        for field_name, field_info in response_model.model_fields.items():
            if field_name in self.payload_overrides:
                built[field_name] = self.payload_overrides[field_name]
            else:
                built[field_name] = _default_judge_payload(field_name, field_info.annotation)

        parsed = response_model.model_validate(built)
        telemetry = LLMCallTelemetry(
            pass_name=pass_name,
            provider="fake",
            model="fake-judge-v1",
            latency_ms=12.5,
            input_tokens=max(10, len(user_prompt) // 4),
            output_tokens=120,
            retries=0,
        )
        return parsed, telemetry


def _default_judge_payload(criterion_id: str, annotation: Any) -> dict[str, Any]:
    """Build a valid default payload for any criterion's judge output model."""
    defaults: dict[str, dict[str, Any]] = {
        "accuracy": {
            "claims": ["Battery capacity dropped by 12% after 500 cycles."],
            "unsupported_claims": [],
            "fidelity_rating": 5,
            "rationale": "All factual claims match the source text.",
        },
        "relevance": {
            "salience_rating": 4,
            "filler_rating": 5,
            "rationale": "Retains the core takeaway with minimal filler.",
        },
        "hook_effectiveness": {
            "scroll_stop_rating": 4,
            "novelty_specificity_rating": 4,
            "hook_pattern": "question",
            "rationale": "Direct opening question creates immediate curiosity.",
        },
        "payoff": {
            "promise_resolved": True,
            "payoff_rating": 5,
            "rationale": "Supporting points directly answer the hook's question.",
        },
        "flow": {
            "logical_progression_rating": 4,
            "narrative_arc_rating": 4,
            "rationale": "Points build cleanly from cause to practical fix.",
        },
        "engagement": {
            "retention_interest_rating": 4,
            "has_curiosity_gap": True,
            "rationale": "Direct audience address and pacing sustain interest.",
        },
        "ending_loop": {
            "wrap_up_loop_rating": 4,
            "feels_abrupt": False,
            "rationale": "Clear closing action wraps up the script smoothly.",
        },
        "clarity": {
            "comprehension_rating": 5,
            "rationale": "Short conversational lines are easy to follow on one listen.",
        },
        "pacing": {
            "pacing_consistency_rating": 4,
            "rationale": "Balanced runtime fits a 35-second vertical short.",
        },
        "spoken_naturalness": {
            "conversational_tone_rating": 5,
            "rationale": "Uses contractions and natural spoken cadence.",
        },
        "visualizability": {
            "broll_density_rating": 4,
            "visual_alignment_rating": 4,
            "rationale": "Concrete objects and actions map easily to B-roll.",
        },
    }
    if criterion_id in defaults:
        return defaults[criterion_id]
    raise KeyError(f"No default fake payload defined for criterion '{criterion_id}' ({annotation})")


@dataclass
class FakeMLBackend:
    """Deterministic offline MLBackend using bag-of-words hashing embeddings + lexical NLI."""

    embed_calls: list[list[str]] = field(default_factory=list)
    nli_calls: list[tuple[str, str]] = field(default_factory=list)
    fail_embed: Exception | None = None
    fail_nli: Exception | None = None

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        batch = list(texts)
        self.embed_calls.append(batch)
        if self.fail_embed is not None:
            raise self.fail_embed
        vectors: list[list[float]] = []
        for text in batch:
            vec = [0.0] * 16
            for token in text.lower().split():
                idx = sum(ord(ch) for ch in token) % 16
                vec[idx] += 1.0
            vectors.append(vec)
        return vectors

    def nli_score(self, premise: str, hypothesis: str) -> NLIScores:
        self.nli_calls.append((premise, hypothesis))
        if self.fail_nli is not None:
            raise self.fail_nli
        p_tokens = set(premise.lower().split())
        h_tokens = set(hypothesis.lower().split())
        overlap = len(p_tokens & h_tokens) / max(1, len(h_tokens))
        ent = min(0.95, max(0.15, overlap + 0.35))
        con = max(0.02, 0.25 - overlap * 0.2)
        neu = max(0.0, 1.0 - ent - con)
        return NLIScores(
            entailment=round(ent, 4),
            neutral=round(neu, 4),
            contradiction=round(con, 4),
        )


@pytest.fixture
def baseline_script() -> ScriptInput:
    """35-second baseline script with source_text (~88 words)."""
    return ScriptInput(
        hook="Why does your phone battery die faster after one year?",
        points=[
            (
                "First, look at heat when you fast-charge overnight. "
                "Lab tests in 2024 showed batteries lose 12% capacity after 500 hot cycles."
            ),
            (
                "Instead, turn on the 80% charge limit in your phone settings. "
                "You'll cut high-voltage stress in half without changing your daily routine."
            ),
            (
                "Next, pull off thick cases before plugging in so heat escapes fast. "
                "Follow for more practical tech fixes you can try tonight."
            ),
        ],
        source_text=(
            "A 2024 smartphone hardware study found that lithium-ion batteries exposed to "
            "elevated heat during overnight fast charging lose roughly 12% of their original "
            "capacity after 500 charge cycles. Enabling an 80% charge limit cuts high-voltage "
            "cell stress in half, and removing insulated cases during charging helps dissipate "
            "heat faster."
        ),
    )


@pytest.fixture
def hallucinated_number_script() -> ScriptInput:
    """Script containing numbers that contradict source_text."""
    return ScriptInput(
        hook="Did you know your battery loses 95% of its life in 2019?",
        points=[
            "Studies prove 95% of battery capacity vanishes after just 10 charges.",
            "So buy a new phone every Tuesday to stay safe.",
        ],
        source_text="A 2024 study showed batteries lose 12% capacity after 500 cycles.",
    )


@pytest.fixture
def over_length_script() -> ScriptInput:
    """90-second over-length script (~220 words)."""
    chunk = "This detailed explanation keeps stretching the runtime much longer."
    long_point = " ".join([chunk] * 10)
    return ScriptInput(
        hook=(
            "Here is a very long opening sentence that takes far too many words "
            "to reach the actual point."
        ),
        points=[long_point, long_point, "Finally, that wraps up the ninety second script."],
        source_text="Short summary source.",
    )


@pytest.fixture
def single_point_script() -> ScriptInput:
    """Valid script with only one supporting point."""
    return ScriptInput(
        hook="Want sharper focus in 60 seconds?",
        points=["Put your phone in another room and watch your deep work double."],
    )


@pytest.fixture
def no_source_script() -> ScriptInput:
    """Script with source_text omitted."""
    return ScriptInput(
        hook="Stop writing hooks that sound like textbooks.",
        points=[
            "You've got three seconds before viewers swipe away.",
            "Show a concrete visual right away, then deliver the payoff fast.",
        ],
        source_text=None,
    )
