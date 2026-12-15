"""Phase 4 CLI tests via typer.testing.CliRunner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from script_reviewer.cli import app
from script_reviewer.models import ScriptInput
from tests.conftest import FakeLLMProvider

runner = CliRunner()


def test_cli_json_file_no_llm_and_format_json(
    tmp_path: Path,
    baseline_script: ScriptInput,
) -> None:
    input_path = tmp_path / "script.json"
    input_path.write_text(baseline_script.model_dump_json(), encoding="utf-8")

    result = runner.invoke(app, [str(input_path), "--no-llm", "--no-ml", "--format", "json"])
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["schema_version"] == "1.1.0"
    assert payload["skipped_count"] == 3  # accuracy, relevance, payoff
    assert payload["degraded_count"] == 8
    assert payload["criteria"]["accuracy"]["normalized_score"] is None
    assert payload["criteria"]["pacing"]["status"] == "degraded"


def test_cli_stdin_source_file_override_and_only_exclude(tmp_path: Path) -> None:
    source_path = tmp_path / "article.txt"
    source_path.write_text("Battery capacity drops 12% after 500 cycles.", encoding="utf-8")
    stdin_payload = json.dumps(
        {
            "hook": "Want longer battery life?",
            "points": ["Avoid heat while charging.", "Use an 80% cap overnight."],
        }
    )

    result = runner.invoke(
        app,
        [
            "--source-file",
            str(source_path),
            "--only",
            "pacing,clarity,flow",
            "--exclude",
            "flow",
            "--no-llm",
            "--no-ml",
            "--format",
            "json",
        ],
        input=stdin_payload,
    )
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert list(payload["criteria"].keys()) == ["pacing", "clarity"]


def test_cli_table_verbose_and_criterion_expansion(
    tmp_path: Path,
    baseline_script: ScriptInput,
) -> None:
    input_path = tmp_path / "script.json"
    input_path.write_text(baseline_script.model_dump_json(), encoding="utf-8")

    table_res = runner.invoke(app, [str(input_path), "--no-llm", "--no-ml"])
    assert table_res.exit_code == 0
    assert "Overall Score:" in table_res.stdout

    crit_res = runner.invoke(
        app, [str(input_path), "--no-llm", "--no-ml", "--criterion", "pacing"]
    )
    assert crit_res.exit_code == 0
    assert "estimated_duration_s" in crit_res.stdout


def test_cli_invalid_input_and_provider_error_exit_codes(
    tmp_path: Path,
    baseline_script: ScriptInput,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad_res = runner.invoke(app, ["--no-llm"], input="{not valid json")
    assert bad_res.exit_code == 2

    bad_lang = runner.invoke(
        app,
        ["--no-llm"],
        input=json.dumps({"hook": "Hola", "points": ["Uno"], "language": "es"}),
    )
    assert bad_lang.exit_code == 2

    input_path = tmp_path / "script.json"
    input_path.write_text(baseline_script.model_dump_json(), encoding="utf-8")
    failing_provider = FakeLLMProvider(
        fail_passes={
            "source_grounded": RuntimeError("503 Service Unavailable"),
            "script_craft": RuntimeError("503 Service Unavailable"),
        }
    )
    monkeypatch.setattr(
        "script_reviewer.orchestrator.build_llm_provider",
        lambda cfg: failing_provider,
    )
    err_res = runner.invoke(
        app,
        [
            str(input_path),
            "--no-ml",
            "--provider",
            "openai",
            "--model",
            "gpt-4o-mini",
            "--format",
            "json",
        ],
        env={"OPENAI_API_KEY": "sk-test-key"},
    )
    assert err_res.exit_code == 1
    payload = json.loads(err_res.stdout)
    assert payload["criteria"]["pacing"]["status"] == "degraded"
    assert any(t["error"] is not None for t in payload["llm_telemetry"])

    conflict_res = runner.invoke(app, [str(input_path), "--no-ml", "--ml"])
    assert conflict_res.exit_code == 2


def test_cli_validates_criterion_before_llm_and_handles_bad_paths(
    tmp_path: Path,
    baseline_script: ScriptInput,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path = tmp_path / "script.json"
    input_path.write_text(baseline_script.model_dump_json(), encoding="utf-8")

    called = False

    def _should_not_be_called(cfg: object) -> object:
        nonlocal called
        called = True
        raise AssertionError("LLM provider should not be invoked for invalid --criterion")

    monkeypatch.setattr("script_reviewer.orchestrator.build_llm_provider", _should_not_be_called)

    bad_crit = runner.invoke(
        app,
        [str(input_path), "--criterion", "nonexistent", "--provider", "openai"],
        env={"OPENAI_API_KEY": "sk-test-key"},
    )
    assert bad_crit.exit_code == 2
    assert not called

    bad_dir = runner.invoke(app, [str(tmp_path), "--no-llm"])
    assert bad_dir.exit_code == 2

    bad_dur = runner.invoke(app, [str(input_path), "--no-llm", "--duration", "45-30"])
    assert bad_dur.exit_code == 2

    json_with_crit = runner.invoke(
        app,
        [str(input_path), "--no-llm", "--no-ml", "--criterion", "pacing", "--format", "json"],
    )
    assert json_with_crit.exit_code == 0
    assert json.loads(json_with_crit.stdout)["schema_version"] == "1.1.0"
