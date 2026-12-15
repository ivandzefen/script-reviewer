"""Command-line interface for script-reviewer."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated, Literal

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from script_reviewer.evaluators import resolve_evaluators
from script_reviewer.exceptions import (
    ProviderConfigurationError,
    UnsupportedLanguageError,
)
from script_reviewer.models import (
    CriterionResult,
    EvaluationConfig,
    EvaluationReport,
    ProviderName,
    ScriptInput,
)
from script_reviewer.orchestrator import ScriptReviewer
from script_reviewer.providers import resolve_llm_config

app = typer.Typer(
    name="script-reviewer",
    help="Evaluate short-form vertical video scripts across 11 criteria.",
    add_completion=False,
    no_args_is_help=False,
)


def _parse_range(raw: str, label: str) -> tuple[float, float]:
    parts = raw.split("-", maxsplit=1)
    if len(parts) != 2:
        raise ValueError(f"Invalid {label} '{raw}'. Expected MIN-MAX (for example, 30-45).")
    low, high = float(parts[0]), float(parts[1])
    if low <= 0 or high <= 0 or low > high:
        raise ValueError(f"Invalid {label} '{raw}'. Expected 0 < MIN <= MAX.")
    return (low, high)


def _parse_csv(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    items = [part.strip() for part in raw.split(",") if part.strip()]
    return items if items else None


def _load_script_input(input_file: Path | None, source_file: Path | None) -> ScriptInput:
    if input_file is not None and str(input_file) != "-":
        if not input_file.exists():
            raise FileNotFoundError(f"Input file not found: {input_file}")
        raw_text = input_file.read_text(encoding="utf-8")
    else:
        if sys.stdin.isatty():
            raise ValueError(
                "No input provided. Pass an INPUT_FILE path or pipe JSON to stdin."
            )
        raw_text = sys.stdin.read()

    if not raw_text.strip():
        raise ValueError("Input JSON is empty.")

    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON input: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError("Input JSON root must be an object with 'hook' and 'points'.")

    if source_file is not None:
        if not source_file.exists():
            raise FileNotFoundError(f"Source file not found: {source_file}")
        payload["source_text"] = source_file.read_text(encoding="utf-8")

    return ScriptInput.model_validate(payload)


def _format_score(score: float | None) -> str:
    return f"{score:.2f}" if score is not None else "n/a"


def _render_table(
    report: EvaluationReport,
    *,
    verbose: bool,
    criterion: str | None,
    console: Console,
) -> None:
    if criterion is not None:
        if criterion not in report.criteria:
            raise ValueError(
                f"Criterion '{criterion}' not found in report. "
                f"Available: {sorted(report.criteria)}"
            )
        _render_criterion_details(report.criteria[criterion], console)
        return

    table = Table(title="Short-Form Video Script Review")
    table.add_column("Criterion", style="bold")
    table.add_column("Category")
    table.add_column("Score", justify="right")
    table.add_column("Status")
    table.add_column("Tiers")
    table.add_column("Summary")

    for res in report.criteria.values():
        tiers = ",".join(res.executed_tiers) if res.executed_tiers else "-"
        table.add_row(
            res.criterion_id,
            res.category,
            _format_score(res.normalized_score),
            res.status,
            tiers,
            res.summary,
        )

    console.print(table)
    console.print(
        f"Overall Score: {_format_score(report.overall_score)} "
        f"(evaluated={report.evaluated_count}, degraded={report.degraded_count}, "
        f"skipped={report.skipped_count})"
    )

    if verbose:
        for res in report.criteria.values():
            _render_criterion_details(res, console)


def _render_criterion_details(res: CriterionResult, console: Console) -> None:
    detail_table = Table(
        title=(
            f"{res.display_name} ({res.criterion_id}) — "
            f"score={_format_score(res.normalized_score)} [{res.status}]"
        )
    )
    detail_table.add_column("Metric")
    detail_table.add_column("Tier")
    detail_table.add_column("Raw Value")
    detail_table.add_column("Normalized", justify="right")
    detail_table.add_column("Details")

    for metric in res.metrics:
        raw_str = (
            json.dumps(metric.raw_value)
            if isinstance(metric.raw_value, list)
            else str(metric.raw_value)
        )
        detail_table.add_row(
            metric.name,
            metric.tier,
            raw_str,
            _format_score(metric.normalized_score),
            metric.details or "",
        )
    console.print(detail_table)


@app.command()
def review(
    input_file: Annotated[
        Path | None,
        typer.Argument(help="Path to JSON input file, or '-' / piped stdin."),
    ] = None,
    source_file: Annotated[
        Path | None,
        typer.Option("--source-file", help="Path to source text file (overrides source_text)."),
    ] = None,
    duration: Annotated[
        str,
        typer.Option("--duration", help="Target duration range in seconds (MIN-MAX)."),
    ] = "30-45",
    wpm: Annotated[
        str,
        typer.Option("--wpm", help="Speaking rate range in words per minute (MIN-MAX)."),
    ] = "130-160",
    only: Annotated[
        str | None,
        typer.Option("--only", help="Comma-separated criterion IDs to run."),
    ] = None,
    exclude: Annotated[
        str | None,
        typer.Option("--exclude", help="Comma-separated criterion IDs to exclude."),
    ] = None,
    no_llm: Annotated[
        bool,
        typer.Option("--no-llm", help="Disable LLM-as-a-Judge and run local checks only."),
    ] = False,
    no_ml: Annotated[
        bool,
        typer.Option("--no-ml", help="Disable optional local ONNX ML models."),
    ] = False,
    require_ml: Annotated[
        bool,
        typer.Option("--ml", help="Require optional local ONNX ML extra (exit 2 if missing)."),
    ] = False,
    provider: Annotated[
        ProviderName | None,
        typer.Option(
            "--provider",
            help="LLM provider (openai, anthropic, google, openai_compatible).",
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="LLM model identifier."),
    ] = None,
    base_url: Annotated[
        str | None,
        typer.Option("--base-url", help="Base URL for openai_compatible endpoints."),
    ] = None,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "--raw", help="Expand raw metrics for every criterion."),
    ] = False,
    criterion: Annotated[
        str | None,
        typer.Option("--criterion", help="Expand raw metrics for one specific criterion ID."),
    ] = None,
    output_format: Annotated[
        Literal["table", "json"],
        typer.Option("--format", help="Output format: table or json."),
    ] = "table",
) -> None:
    """Evaluate a pre-split short-form video script."""
    err_console = Console(stderr=True)
    out_console = Console(stderr=False)

    try:
        script = _load_script_input(input_file, source_file)
        config = EvaluationConfig(
            target_duration_seconds=_parse_range(duration, "duration"),
            wpm_range=_parse_range(wpm, "wpm"),
            only=_parse_csv(only),
            exclude=_parse_csv(exclude) or [],
        )
        active_ids = {
            ev.meta.id for ev in resolve_evaluators(only=config.only, exclude=config.exclude)
        }
        if criterion is not None and criterion not in active_ids:
            raise ValueError(
                f"Criterion '{criterion}' not found in selected evaluators. "
                f"Available: {sorted(active_ids)}"
            )
        config_warnings: list[str] = []
        if criterion is not None and output_format == "json":
            config_warnings.append("--criterion is ignored when --format json is used.")
        llm_config = None
        disabled_reason = "llm_disabled" if no_llm else "llm_unconfigured"
        if not no_llm:
            llm_config = resolve_llm_config(
                provider=provider,
                model=model,
                base_url=base_url,
                warnings=config_warnings,
            )
    except (
        OSError,
        UnicodeDecodeError,
        ValueError,
        ValidationError,
        UnsupportedLanguageError,
        ProviderConfigurationError,
    ) as exc:
        err_console.print(f"Error: {exc}")
        raise typer.Exit(code=2) from None

    if no_ml and require_ml:
        err_console.print("Error: --no-ml and --ml cannot be used together.")
        raise typer.Exit(code=2)

    reviewer = ScriptReviewer(
        config=config,
        llm_config=llm_config,
        llm_disabled_reason=disabled_reason,
        enable_ml=not no_ml,
        require_ml=require_ml,
    )
    try:
        report = reviewer.evaluate(script)
    except (ValueError, ProviderConfigurationError) as exc:
        err_console.print(f"Error: {exc}")
        raise typer.Exit(code=2) from None

    for warning in [*config_warnings, *report.warnings]:
        err_console.print(f"Warning: {warning}")

    try:
        if output_format == "json":
            sys.stdout.write(report.model_dump_json(indent=2) + "\n")
        else:
            _render_table(report, verbose=verbose, criterion=criterion, console=out_console)
    except ValueError as exc:
        err_console.print(f"Error: {exc}")
        raise typer.Exit(code=2) from None

    if any(t.error is not None for t in report.llm_telemetry):
        raise typer.Exit(code=1)


def main() -> None:
    """Console entry point for script-reviewer."""
    app()
