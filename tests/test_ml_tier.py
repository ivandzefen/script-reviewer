"""v2 unit & integration tests for optional ONNX [ml] tier, chunking, and degradation."""

from __future__ import annotations

import pytest

from script_reviewer.context import EvalContext
from script_reviewer.exceptions import ProviderConfigurationError
from script_reviewer.ml import build_ml_backend, chunk_text, cosine_similarity
from script_reviewer.models import EvaluationConfig, MLConfig, ScriptInput
from script_reviewer.orchestrator import ScriptReviewer
from tests.conftest import FakeLLMProvider, FakeMLBackend


def test_chunk_text_and_cosine_similarity() -> None:
    words = [f"w{i}" for i in range(250)]
    chunks = chunk_text(" ".join(words), chunk_size_words=100, overlap_words=20)
    assert len(chunks) == 3
    assert len(chunks[0].split()) == 100
    assert chunks[0].split()[-20:] == chunks[1].split()[:20]

    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([], []) == 0.0


def test_eval_context_batches_and_caches_embeddings(baseline_script: ScriptInput) -> None:
    ml = FakeMLBackend()
    ctx = EvalContext(script=baseline_script, ml_backend=ml, ml_config=MLConfig())

    _ = ctx.hook_embedding
    _ = ctx.point_embeddings
    _ = ctx.source_chunk_embeddings
    # Second access must hit cache without extra embed() calls.
    _ = ctx.point_embeddings
    _ = ctx.source_chunk_embeddings

    assert len(ml.embed_calls) == 2
    assert len(ml.embed_calls[0]) == 1 + len(baseline_script.points)
    assert len(ml.embed_calls[1]) == len(ctx.source_chunks)


async def test_ml_only_mode_scores_accuracy_relevance_and_payoff_offline(
    baseline_script: ScriptInput,
) -> None:
    ml = FakeMLBackend()
    reviewer = ScriptReviewer(ml_backend=ml)
    report = await reviewer.aevaluate(baseline_script)

    assert report.schema_version == "1.1.0"
    assert report.skipped_count == 0
    assert report.degraded_count == 11
    for cid in ("accuracy", "relevance", "payoff", "flow", "hook_effectiveness", "ending_loop"):
        res = report.criteria[cid]
        assert "ml" in res.executed_tiers
        assert res.normalized_score is not None
        assert 0.0 <= res.normalized_score <= 1.0


async def test_full_three_tier_mode_combines_core_ml_and_llm(
    baseline_script: ScriptInput,
) -> None:
    ml = FakeMLBackend()
    llm = FakeLLMProvider()
    reviewer = ScriptReviewer(ml_backend=ml, llm_provider=llm)
    report = await reviewer.aevaluate(baseline_script)

    assert report.evaluated_count == 11
    assert report.skipped_count == 0
    assert report.degraded_count == 0
    for cid in ("accuracy", "relevance", "payoff", "flow", "hook_effectiveness", "ending_loop"):
        res = report.criteria[cid]
        assert res.status == "complete"
        assert "ml" in res.executed_tiers
        assert "llm" in res.executed_tiers


async def test_ml_not_installed_degrades_gracefully_and_strict_raises(
    baseline_script: ScriptInput,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("script_reviewer.ml.is_ml_available", lambda: False)

    assert build_ml_backend(strict=False) is None
    with pytest.raises(ProviderConfigurationError, match="uv sync --extra ml"):
        build_ml_backend(strict=True)

    reviewer = ScriptReviewer(llm_provider=FakeLLMProvider(), enable_ml=True)
    report = await reviewer.aevaluate(baseline_script)
    assert report.criteria["accuracy"].status == "complete"
    assert report.criteria["accuracy"].skipped_tiers["ml"] == "ml_not_installed"


async def test_ml_runtime_error_is_isolated_from_core_and_llm(
    baseline_script: ScriptInput,
) -> None:
    ml = FakeMLBackend(fail_embed=RuntimeError("ONNX session crashed"))
    llm = FakeLLMProvider()
    reviewer = ScriptReviewer(
        config=EvaluationConfig(only=["accuracy", "flow"]),
        ml_backend=ml,
        llm_provider=llm,
    )
    report = await reviewer.aevaluate(baseline_script)
    assert report.criteria["accuracy"].status == "complete"
    assert "ml_error:" in report.criteria["accuracy"].skipped_tiers["ml"]
    assert any("Local ML evaluation failed" in w for w in report.warnings)
