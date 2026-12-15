# Short-Form Video Script Reviewer (`script-reviewer`)

*   **Author:** ivan
*   **Status:** Implemented (v2 — `0.2.0`, `schema_version = "1.1.0"`)
*   **Date:** 2026-12-16

--------------------------------------------------------------------------------

## Overview

`script-reviewer` is a Python 3.13 library and command-line tool that evaluates short-form vertical video scripts (30–45 seconds by default) against the 11 evaluation criteria defined in [script evaluation for short video.md](../../script%20evaluation%20for%20short%20video.md): Accuracy, Relevance, Hook Effectiveness, Payoff, Flow, Engagement, Ending & Loop Strength, Clarity, Pacing & Duration Fit, Spoken Naturalness, and Visualizability.

Callers pass pre-split input (`hook`, `points`, and optional `source_text`) and receive a structured evaluation report showing normalized scores (`0.0–1.0`) by default, with raw metrics, tier provenance, and written diagnostics available on demand. Each criterion is defined independently so callers can run, test, or extend any subset of evaluators, while the tool coordinates pure-Python heuristics and API-backed LLM-as-a-Judge calls across OpenAI-compatible endpoints and major providers (OpenAI, Anthropic/Claude, Google/Gemini).

## The Problem

Short-form video scripts distilled from articles, notes, or transcripts fail in predictable ways: hooks run too long to stop a scroll, claims drift away from the source text, supporting points fail to answer the hook's promise, pacing overflows a 30–45 second runtime, or phrasing reads like an essay instead of natural speech.

Manual review is slow and inconsistent across editors, while ad-hoc LLM prompts mix objective measurements (exact word counts, speaking runtime, readability, numeric drift) with subjective judgments in a single opaque answer. Running 11 separate LLM prompts per script multiplies input token cost whenever a long `source_text` is present, and bundling heavy local ML stacks (`torch`, `spaCy`) into a base CLI tool causes multi-gigabyte installs, slow startup, and Python 3.13 packaging risks.

`script-reviewer` addresses these gaps by pairing fast, deterministic pure-Python measurements with structured, multi-provider LLM-as-a-Judge evaluation behind one consistent schema—giving both automated Python pipelines and human CLI users repeatable, transparent scores without hiding what was or was not verified.

## Goals

*   **Dual interface over one schema:** Provide both a Python 3.13 library API (sync and async) and a `script-reviewer` CLI backed by a single typed `EvaluationReport` schema.
*   **Complete 11-criterion coverage:** Implement all 11 criteria from [script evaluation for short video.md](../../script%20evaluation%20for%20short%20video.md) with independently defined evaluators that can run individually or in any selected subset.
*   **Provider-agnostic LLM judging:** Support any OpenAI-compatible endpoint alongside OpenAI, Anthropic (Claude), and Google (Gemini) for LLM-as-a-Judge evaluation, using a two-pass bundle that avoids repeating long `source_text` across unrelated criteria.
*   **Lightweight base install with optional ONNX `[ml]` tier:** Core package depends only on pure-Python/lightweight libraries (`pydantic`, `pydantic-ai-slim`, `typer`, `rich`, `textstat`), while optional local ONNX embeddings (`fastembed`) and quantized DeBERTa-v3 NLI (`onnxruntime`) live behind `[ml]` with zero `torch` or `spaCy` dependencies.
*   **Abstention-aware, comparable scoring:** Normalize criterion scores to `0.0–1.0` (higher is better) and pair every score with execution status (`complete`, `degraded`, or `skipped`) plus executed and skipped tiers—abstaining (`score=None`) when a criterion's minimum signal floor is not met rather than emitting proxy scores.
*   **Progressive detail without a UI:** Show a compact normalized-score summary by default and expose raw metrics, per-metric tiers, and judge reasoning via CLI flags (`--verbose`/`--raw`, `--criterion`, `--format json`) and nested Python report objects.
*   **Language isolation for future expansion:** Focus v1 on English scripts while isolating English-specific wordlists, readability helpers, and speaking-rate defaults in a dedicated `en` module so additional languages can be added without rewriting evaluators.
*   **Deterministic offline testability:** Keep all evaluation logic testable offline using mocked LLM transports and golden script fixtures.

## Non-Goals

*   **Script generation or rewriting:** The tool evaluates scripts and reports diagnostics; it does not rewrite or generate scripts.
*   **Persistence or batch history:** No database, run history store, or batch job queue.
*   **Interactive UI or TUI:** No web app, desktop app, or interactive terminal UI; CLI output stays pipe-friendly and scriptable.
*   **Non-English heuristics:** Only the English module isolation boundary is in scope; non-English locales fail during input validation with `UnsupportedLanguageError`.
*   **Raw script segmentation:** Callers provide pre-split `hook`, `points`, and optional `source_text`; the tool does not parse unstructured prose into hook/points.

## Open Questions

None.

## Critical User Journeys (CUJs)

### CUJ 1: Human Editor Reviews a Script via CLI

*   **Given**: `script-reviewer` is installed, an LLM provider API key (or OpenAI-compatible endpoint) is configured via environment variables or flags, and the editor has a JSON script file containing `hook`, `points`, and `source_text`.
*   **When**: The editor runs `script-reviewer script.json` (and optionally reruns with `--verbose`, `--criterion accuracy`, or `--format json`).
*   **Then**: The CLI prints a compact table of normalized `0.0–1.0` scores and tier status for all 11 criteria by default, reveals raw metrics and judge explanations when expanded via flags, and writes warnings or progress strictly to `stderr` so `--format json` produces valid JSON on `stdout`.

### CUJ 2: Python Pipeline Evaluates Scripts Programmatically

*   **Given**: A script-generation service imports `script_reviewer` in Python 3.13, constructs a `ScriptInput(hook=..., points=[...], source_text=...)`, and configures an `LLMConfig` (OpenAI, Claude, Gemini, or an OpenAI-compatible server).
*   **When**: The service calls `reviewer.evaluate(script)` (sync) or `await reviewer.aevaluate(script)` (async), optionally restricting to a subset of criteria.
*   **Then**: The library returns a typed `EvaluationReport` with top-level normalized scores, nested raw `MetricValue` items, per-criterion status, and LLM telemetry (model ID, token counts, latency) without printing to `stdout`.

### CUJ 3: Offline / Heuristic-Only Run or Missing Source Text

*   **Given**: A user runs `script-reviewer` with `--no-llm` (or with no provider/API key configured), or omits `source_text` because they only want to check script craft.
*   **When**: The evaluation executes.
*   **Then**: Pure-Python heuristics run within the `<20ms` target budget. When `source_text` is omitted, `Accuracy` and `Relevance` report `normalized_score=None`, `status="skipped"`, and reason `no_source_text`. When LLM judging is disabled or unconfigured, `Accuracy`, `Relevance`, and `Payoff` report `normalized_score=None`, `status="skipped"`, and reason `llm_disabled` or `llm_unconfigured`, while the remaining 8 heuristic-capable criteria report `status="degraded"` using their pure-Python metrics.

### CUJ 4: Standalone Single-Evaluator Execution and Extension

*   **Given**: A developer wants to unit-test or run a single criterion (for example, `PacingEvaluator` or a custom evaluator) in isolation.
*   **When**: The developer invokes that evaluator directly or passes `EvaluationConfig(only=["pacing"])` to the orchestrator.
*   **Then**: Only that evaluator's deterministic checks (and, if LLM is configured, its single `JudgeSpec`) execute, producing a standard `CriterionResult` without running unrelated evaluators or sending unnecessary prompts.

--------------------------------------------------------------------------------

## Technical Plan (Architecture)

### 1. System Architecture & Data Flow

`script-reviewer` uses a layered, transport-free evaluator architecture. Evaluators never import LLM SDKs or call other evaluators; instead, each evaluator declares pure-Python measurement logic and an optional typed `JudgeSpec`. The `ScriptReviewer` orchestrator owns context creation, two-pass LLM bundling, concurrency, and report assembly.

```text
+-----------------------------------------------------------------------------+
|  CLI (`script-reviewer` via typer/rich)   |   Python API (`ScriptReviewer`) |
|  JSON file or stdin + flags               |   evaluate() / aevaluate()      |
+---------------------+---------------------+-----------------+---------------+
                      |                                       |
                      +-------------------+-------------------+
                                          v
                          +--------------------------------+
                          | ScriptInput + EvaluationConfig |
                          | (hook, points, source_text?)   |
                          +---------------+----------------+
                                          |
                                          v
+-----------------------------------------------------------------------------+
|                        ScriptReviewer (Orchestrator)                        |
|                                                                             |
|  1. Build immutable, lazy-memoized EvalContext(script, en_constants)        |
|  2. Run deterministic checks across selected Evaluators (target: <20ms)     |
|  3. Collect JudgeSpecs from selected Evaluators -> JudgeCoordinator         |
|       +-- Pass 1 (source_grounded): Accuracy + Relevance (with source_text) |
|       +-- Pass 2 (script_craft):    9 craft criteria (hook + points only)   |
|       (Both passes run concurrently via asyncio.gather)                     |
|  4. Route typed JudgeOutput back to each Evaluator.combine()                |
|  5. Assemble EvaluationReport (normalized scores + raw metrics + telemetry) |
+-----------------------------------------+-----------------------------------+
                                          |
                                          v
                 +-----------------------------------------------+
                 |  LLMProvider Protocol (`pydantic-ai-slim`)    |
                 |  OpenAI | Anthropic | Gemini | OpenAI-Compat  |
                 +-----------------------------------------------+
```

### 2. Core Data Contracts (`pydantic` v2)

All models live in `script_reviewer.models` and serialize directly to JSON.

*   **`ScriptInput`**:
    *   `hook: str` (non-empty after stripping whitespace)
    *   `points: list[str]` (`min_length=1`, every entry non-empty after stripping whitespace; `len(points) == 1` is valid—adjacent-point Flow and point-balance metrics mark `skipped` with reason `insufficient_points`)
    *   `source_text: str | None = None` (optional; when `None` or blank, `Accuracy` and `Relevance` skip with reason `no_source_text`)
    *   `language: str = "en"` (unsupported locales raise `UnsupportedLanguageError` during validation)
*   **`EvaluationConfig`**:
    *   `target_duration_seconds: tuple[float, float] = (30.0, 45.0)` (`0 < min <= max`)
    *   `wpm_range: tuple[float, float] = (130.0, 160.0)` (`0 < min <= max`)
    *   `only: list[str] | None = None` (`None` runs all 11 criteria)
    *   `exclude: list[str] = []` (removed from `only` if both are set)
    *   `max_source_text_tokens: int = 32_000` (hard cap on estimated `source_text` tokens)
    *   `source_text_overflow: Literal["truncate", "fail"] = "truncate"` (behavior when `source_text` exceeds `max_source_text_tokens`)
*   **`LLMConfig`**:
    *   `provider: Literal["openai", "anthropic", "google", "openai_compatible"]`
    *   `model: str`
    *   `api_key: SecretStr | None = None` (never logged or serialized)
    *   `base_url: str | None = None` (required for `openai_compatible` endpoints such as Ollama, vLLM, OpenRouter)
    *   `structured_output_mode: Literal["auto", "native", "tool", "prompted"] = "auto"`
    *   `timeout_seconds: float = 45.0` (`> 0`)
    *   `max_retries: int = 2` (`>= 0`)
    *   `max_tokens: int = 2048` (`> 0`)
    *   `temperature: float | None = 0.0` (set `None` for reasoning models that reject `temperature`)
*   **`MetricValue`**:
    *   `name: str`, `tier: Literal["core", "llm"]`, `raw_value: float | int | str | bool | list[str] | None`, `normalized_score: float | None` (`0.0–1.0`), `unit: str | None`, `details: str | None`
*   **`CriterionResult`**:
    *   `criterion_id: str`, `display_name: str`, `category: Literal["fidelity", "narrative", "production"]`
    *   `normalized_score: float | None` (`0.0–1.0`, higher is always better; `None` when abstaining)
    *   `status: Literal["complete", "degraded", "skipped"]`
    *   `executed_tiers: list[Literal["core", "llm"]]`
    *   `skipped_tiers: dict[Literal["core", "llm"], str]` (reasons: `llm_unconfigured`, `llm_disabled`, `llm_error`, `no_source_text`, `insufficient_points`)
    *   `summary: str` (short human-readable takeaway)
    *   `metrics: list[MetricValue]` (raw expandable metrics)
*   **`EvaluationReport`**:
    *   `schema_version: str = "1.0.0"`
    *   `package_version: str` (from `importlib.metadata.version("script-reviewer")`)
    *   `rubric_version: str = RUBRIC_VERSION` (`"1.0.0"` constant in `models.py`)
    *   `overall_score: float | None` (unweighted mean of non-`None` `CriterionResult.normalized_score` values; never counts skipped criteria as 0)
    *   Computed properties (`@computed_field`): `evaluated_count`, `skipped_count`, `degraded_count` derived directly from `criteria`
    *   `criteria: dict[str, CriterionResult]`
    *   `llm_telemetry: list[LLMCallTelemetry]` (pass name, provider, model, latency_ms, input_tokens, output_tokens, retries, salvaged_criteria, error)
    *   `warnings: list[str]`

### 3. Independent Evaluator Protocol & Lazy `EvalContext`

Every criterion implements the stateless `Evaluator` protocol in `script_reviewer.protocols`:

*   `meta: EvaluatorMeta` (`id`, `display_name`, `category`, `requires_source_text`, `requires_llm_for_score`)
*   `evaluate_core(script: ScriptInput, ctx: EvalContext, config: EvaluationConfig) -> list[MetricValue]`
*   `judge_spec(script: ScriptInput, ctx: EvalContext, config: EvaluationConfig) -> JudgeSpec | None`
*   `combine(core_metrics: list[MetricValue], judge_output: BaseModel | None, skipped_tiers: dict[Tier, str], config: EvaluationConfig) -> CriterionResult`

`EvalContext` is an immutable, per-run `@dataclass(frozen=True)` (without `slots=True`, so `@cached_property` works on Python 3.13) owned by `ScriptReviewer`. It caches only genuinely shared primitives across evaluators:

*   `hook_words: tuple[str, ...]`, `point_words: tuple[tuple[str, ...], ...]`, `full_text: str`, `full_words: tuple[str, ...]`, and `sentences: tuple[str, ...]`—ensuring identical tokenization across Hook, Pacing, Clarity, Engagement, and Spoken Naturalness.
*   Single-consumer calculations (such as number/date extraction in `accuracy.py`, readability in `clarity.py`, or token estimation in `coordinator.py`) stay inside their owning modules rather than bloating `EvalContext`.

### 4. Authoritative 11-Criterion Metric Matrix & Normalization

All LLM judge ratings use a 1–5 integer rubric (`Field(ge=1, le=5)`) with a brief rationale and normalize linearly via `(rating - 1) / 4.0`. Core heuristic metrics normalize to `0.0–1.0` using target-band curves (`band_score`, `upper_bound_score`, `lower_bound_score`).

To prevent weak regex proxies from distorting LLM judgments, hybrid blending is reserved strictly for the 3 criteria with strong objective quantitative signals (`pacing`: `0.7 core / 0.3 llm`; `hook_effectiveness`: `0.5 core / 0.5 llm`; `clarity`: `0.5 core / 0.5 llm`). For the other 8 criteria, when LLM judging runs, `combine()` uses `0.0 core / 1.0 llm` and preserves all pure-Python measurements as raw diagnostic `MetricValue`s. When LLM judging is disabled or fails, `accuracy`, `relevance`, and `payoff` abstain (`normalized_score=None`, `status="skipped"`), while the remaining 8 criteria emit a `degraded` score from their core metrics.

| # | Criterion | Segment | v1 Core (`pure-Python`) Metrics | v1 LLM-as-a-Judge Metrics (`JudgeSpec`) | Blend (Core/LLM) | No-LLM Behavior |
| :- | :-- | :-- | :-- | :-- | :-- | :-- |
| 1 | `accuracy` | `hook + points` vs `source_text` | Exact number/date/percentage overlap vs `source_text` (diagnostic) | Atomic claim verification list, unsupported claim count, factual fidelity (1–5) | `0.0 / 1.0` | **Skip (`score=None`)** |
| 2 | `relevance` | `hook + points` vs `source_text` | Content-word overlap & intra-script bigram redundancy (diagnostic) | Key-point salience (1–5), filler rating (1–5) | `0.0 / 1.0` | **Skip (`score=None`)** |
| 3 | `hook_effectiveness` | `hook` | Word count (`<=15`), estimated time-to-hook (`<=3.0s`), question-hook flag (diagnostic) | Scroll-stop (1–5), novelty & specificity (1–5), hook pattern label | `0.5 / 0.5` | `degraded` (word count & time-to-hook) |
| 4 | `payoff` | `hook` vs `points` | Hook-question flag + lexical term overlap with `points` (diagnostic) | Promise/question resolved bool, satisfaction/payoff (1–5) | `0.0 / 1.0` | **Skip (`score=None`)** |
| 5 | `flow` | `hook`, `points` | Adjacent-point Jaccard continuity (`>=2` points), discourse-marker density | Logical progression (1–5), narrative arc consistency (1–5) | `0.0 / 1.0` | `degraded` (continuity & transitions) |
| 6 | `engagement` | `hook + points` | Direct audience address ratio (`you`/`your`), sentence-length rhythm CV | Retention & interest (1–5, covering emotional shifts & curiosity gaps) | `0.0 / 1.0` | `degraded` (address ratio & rhythm) |
| 7 | `ending_loop` | `hook`, final point | CTA phrase detector, final-line completeness/abruptness check | Loop naturalness & wrap-up strength (1–5), abruptness flag | `0.0 / 1.0` | `degraded` (CTA & completeness) |
| 8 | `clarity` | `hook + points` | Flesch-Kincaid grade, Dale-Chall (`textstat`), difficult-word ratio (`textstat`), syllables/word, max breath-group length | Single-listen comprehension (1–5) | `0.5 / 0.5` | `degraded` (readability & breath-group) |
| 9 | `pacing` | `hook + points` | Total word count, estimated runtime (`130–160 WPM` vs `30–45s`), max single-point share (`<=55%`) | Pacing consistency (1–5) | `0.7 / 0.3` | `degraded` (timing & point balance) |
| 10 | `spoken_naturalness` | `hook + points` | Contraction ratio, average clause length, consonant/sibilant cluster density | Conversational tone & read-aloud naturalness (1–5) | `0.0 / 1.0` | `degraded` (contractions, clauses, clusters) |
| 11 | `visualizability` | `hook + points` | Visual-cue / concrete action keyword density (`en` wordlist) | B-roll opportunity density & visual concept alignment (1–5) | `0.0 / 1.0` | `degraded` (visual-cue density) |

*Spec Drift Resolution:* Section 3 of [script evaluation for short video.md](../../script%20evaluation%20for%20short%20video.md) is authoritative for LLM-as-a-Judge coverage across all 11 criteria. Emotional valence and intensity shifts (listed in Section 2 of [script evaluation for short video.md](../../script%20evaluation%20for%20short%20video.md)) are evaluated inside `engagement`'s LLM retention rubric rather than via a rule-based sentiment lexicon.

### 5. Bundled Two-Pass LLM Orchestration (`JudgeCoordinator`) & Provider Layer

1.  **Declarative `JudgeSpec` Composition:** Each evaluator returns a `JudgeSpec(criterion_id, group, rubric_prompt, output_model, requires_source_text)`. `JudgeCoordinator` dynamically constructs a combined Pydantic wrapper model per pass via `pydantic.create_model`, nesting each evaluator's `output_model` under its unique `criterion_id` field name (preventing field collisions by construction).
2.  **Two-Pass Concurrent Execution:**
    *   `source_grounded` pass: `accuracy` + `relevance` (skipped if `source_text is None` or neither criterion is selected). Receives canonical `<source_text>`, `<hook>`, and `<points>` XML-delimited blocks.
    *   `script_craft` pass: remaining selected criteria (up to 9). Receives `<hook>` and `<points>` only (~150 script tokens; ~1,200–2,000 total prompt tokens including rubrics and schema).
    *   In `aevaluate()`, both passes run concurrently via `asyncio.gather()`. `evaluate()` executes `aevaluate()` via `asyncio.run()`, raising `RuntimeError("ScriptReviewer.evaluate() cannot run inside an active event loop; use await reviewer.aevaluate() instead.")` if called inside an already-running loop.
3.  **Provider Abstraction & Progressive Structured Output:** `PydanticAILLMProvider` implements the narrow `LLMProvider` protocol (`complete_structured(system_prompt, user_prompt, response_model) -> tuple[T, LLMCallTelemetry]`) and is imported lazily inside `build_llm_provider()` so `--no-llm` runs pay zero SDK import cost. In `structured_output_mode="auto"`, the provider attempts native/tool-based structured output first and falls back to prompted JSON output with Pydantic validation when an OpenAI-compatible server rejects tools or strict JSON schemas (caching the resolved mode on the provider instance).
4.  **Partial-Validation Salvage & Fault Isolation:** If a bundled pass fails on schema validation after `max_retries`, `JudgeCoordinator` attempts per-criterion salvage by validating each `criterion_id` sub-object independently from the raw JSON payload (or running a targeted single-criterion retry for only the malformed criterion IDs), recording salvaged/failed IDs in `llm_telemetry` and `warnings`. If a pass fails due to transport/auth/429 errors, `JudgeCoordinator` catches the error, records it in `llm_telemetry` and `warnings`, and passes `judge_output=None` with `skipped_tiers["llm"] = "llm_error: ..."` so all deterministic metrics still return intact.

### 6. Language Isolation (`languages/en.py`)

English-specific constants and helpers live in `script_reviewer.languages.en` (`DEFAULT_WPM_RANGE = (130.0, 160.0)`, contractions, direct-address pronouns, discourse markers, CTA phrases, visual-cue keywords, and `textstat` readability wrappers). `ScriptInput` normalizes `language` by lowercasing and stripping regional subtags (`en-US` -> `en`), raising `UnsupportedLanguageError` for any non-English locale rather than silently applying English heuristics.

### 7. CLI & Library Contract

*   **CLI (`script-reviewer`):**
    *   Invocation: `script-reviewer [INPUT_FILE]` (reads JSON from `stdin` if `-` or omitted when piped).
    *   Flags: `--source-file PATH` (overrides `source_text` in the JSON payload), `--duration MIN-MAX` (default `30-45`), `--wpm MIN-MAX` (default `130-160`), `--only ID[,ID]`, `--exclude ID[,ID]` (`exclude` removes from `only`), `--no-llm`, `--provider`, `--model`, `--base-url`, `--verbose` / `--raw`, `--criterion ID`, `--format table|json`.
    *   Provider resolution precedence: explicit CLI flags / Python kwargs > `SCRIPT_REVIEWER_PROVIDER` / `SCRIPT_REVIEWER_MODEL` / `SCRIPT_REVIEWER_BASE_URL` / `SCRIPT_REVIEWER_API_KEY` > vendor env vars in deterministic order (`OPENAI_API_KEY` -> `ANTHROPIC_API_KEY` -> `GEMINI_API_KEY`). Default models: `openai` -> `gpt-4o-mini`, `anthropic` -> `claude-haiku-4-5`, `google` -> `gemini-2.5-flash`.
    *   Unconfigured vs. misconfigured boundary: if neither `--provider`/`LLMConfig` nor any API key env var is set, `resolve_llm_config()` returns `None` (`llm_unconfigured`, exit `0`). If a provider is explicitly requested without its required API key, without `base_url` (for `openai_compatible`), or without its installed optional extra, `resolve_llm_config()` / `build_llm_provider()` raises `ProviderConfigurationError` (exit `2`).
    *   Exit codes: `0` success (including `--no-llm`, `llm_unconfigured`, and missing-`source_text` skips), `1` runtime LLM provider failure (`any(t.error is not None for t in report.llm_telemetry)`, partial report still emitted), `2` invalid input or configuration.

--------------------------------------------------------------------------------

## Risks & Mitigations

*   **Prompt Injection via Untrusted `source_text` or Script:** Scraped articles or user scripts may contain adversarial instructions attempting to force high ratings or break JSON structure.
    *   *Mitigation:* Wrap `source_text`, `hook`, and `points` in explicit XML delimiters (`<source_text>`, `<hook>`, `<points>`), instruct the judge in the system prompt to treat delimited content strictly as untrusted data, and enforce strict Pydantic `Field(ge=1, le=5)` bounds on every rating.
*   **External Data Transmission to Third-Party LLM APIs:** While no scripts are persisted to disk, enabling LLM judging transmits `source_text`, `hook`, and `points` to the configured external provider.
    *   *Mitigation:* Document this privacy boundary in `README.md`; users handling confidential scripts should pass `--no-llm` or point `provider="openai_compatible"` at a local server (e.g., Ollama/vLLM).
*   **Credential Leakage to Untrusted `openai_compatible` `base_url`:** Falling back to `OPENAI_API_KEY` when `provider="openai_compatible"` could send an OpenAI key to a third-party or plaintext HTTP server.
    *   *Mitigation:* Never fall back to `OPENAI_API_KEY` when `provider="openai_compatible"`; require explicit `api_key` or `SCRIPT_REVIEWER_API_KEY` (allowing an empty placeholder only for local servers that require no auth), and emit a warning on non-TLS non-localhost `base_url`s.
*   **Context-Window Overflow & Runaway Spend on Oversized `source_text`:** Very long transcripts (e.g., 50k words) can exceed provider context windows or inflate token cost.
    *   *Mitigation:* Estimate `source_text` tokens deterministically via `len(source_text) // 4` (`0` when `None`). Emit a warning above `12,000` tokens, and enforce `max_source_text_tokens` (default `32,000`) by truncating with a warning (`source_text_overflow="truncate"`) or failing (`"fail"`).
*   **Bundled LLM Schema-Validation Failure Blast Radius:** A malformed rating on 1 of 9 criteria in `script_craft` could discard 8 valid outputs.
    *   *Mitigation:* Salvage valid per-criterion sub-objects from the raw JSON payload (or retry only failing criterion IDs) and record salvage events in `llm_telemetry` and `warnings`.
*   **Provider Structured-Output Divergence:** Smaller OpenAI-compatible servers often reject tool definitions or strict `response_format` schemas, and reasoning models reject `temperature=0.0`.
    *   *Mitigation:* Support progressive `PromptedOutput` fallback in `structured_output_mode="auto"`, expose `max_tokens` (default `2048`), and allow `temperature=None`.

--------------------------------------------------------------------------------

## Non-Functional Requirements

*   **Security & Privacy:** API keys are stored in `pydantic.SecretStr` and redacted from logs, exceptions, `EvaluationReport`, and CLI output. No script or `source_text` content is persisted to disk.
*   **Performance & Token Economics:** Target `<20ms` per 75–120 word script for pure-Python core checks. The two-pass split avoids sending `source_text` to the 9 craft criteria (keeping Script-Craft prompts around ~1,200–2,000 input tokens total).
*   **Dependency & Startup Footprint:** Core package depends only on `pydantic`, `pydantic-ai-slim`, `typer`, `rich`, and `textstat` (zero runtime downloads; zero `torch`, `transformers`, `spaCy`, `wordfreq`, or `pyyaml` in v1). Optional provider extras (`[openai]`, `[anthropic]`, `[google]`, `[all-providers]`) install vendor SDKs; `openai_compatible` uses the `[openai]` extra.
*   **Observability & Hygiene:** Library modules use `logging.getLogger("script_reviewer")` with `NullHandler` and never write to `stdout`. All CLI progress, warnings, and fallback notices write to `stderr` so `--format json` always produces valid JSON on `stdout`.

--------------------------------------------------------------------------------

## Alternatives Considered

### Alternative A: 11 Independent Imperative LLM Calls per Script

*   **Pros:** Complete isolation between criteria; zero prompt-composition logic in the orchestrator; no risk of cross-criterion score anchoring.
*   **Cons:** Resends `source_text`, `hook`, and `points` up to 11 times per evaluation, multiplying input token spend and triggering rate-limit cascades when `source_text` is long.
*   **Reason for Rejection:** Resending a long `source_text` 11 times adds unnecessary token cost and latency when 9 of the 11 criteria do not use `source_text`. Single-criterion execution still works natively under the two-pass coordinator via `EvaluationConfig(only=[...])`.

### Alternative B: Single Monolithic 11-Criterion LLM Prompt

*   **Pros:** Minimum number of network round-trips (1 API call per script); simplest orchestrator flow.
*   **Cons:** Mixes source-grounded factual claim verification with subjective script-craft ratings in one prompt, causing score anchoring; sends `source_text` to 9 criteria that do not use it; increases JSON-schema truncation and validation failures on smaller OpenAI-compatible models.
*   **Reason for Rejection:** The two-pass split (`source_grounded` vs. `script_craft`) avoids context pollution and reduces structured-output failures while keeping round-trips to at most two concurrent calls.

### Alternative C: Shipping Local ML (`torch`, `sentence-transformers`, `spaCy`) in v1 `[ml]` Extra

*   **Pros:** Enables local NLI entailment, dense embeddings, and dependency parsing offline without an LLM API key.
*   **Cons:** Packaging risk on Python 3.13 for native NLP stacks (`spaCy`/`thinc`/`blis`), multi-GB default CUDA wheels for `torch` under `uv` on Linux, estimated 2–6 GB RAM and 5–20s CLI cold-start overhead for local transformer stacks, and an uncalibrated second scoring path before v1 is validated on real 70–120 word scripts.
*   **Reason for Rejection:** v1 ships with pure-Python heuristics plus bundled LLM-as-a-Judge. Local ML is deferred to v2 using `onnxruntime`, `fastembed`, and quantized ONNX NLI instead of `torch` or `spaCy`.

### Alternative D: Using `litellm` as the Core Multi-Provider LLM Transport

*   **Pros:** Broad out-of-the-box support for dozens of LLM providers behind one completion function.
*   **Cons:** Pulls a large transitive dependency tree that increases CLI cold-start import latency, and does not provide native Pydantic v2 structured-output retry loops on its own.
*   **Reason for Rejection:** `pydantic-ai-slim` (lazily imported behind `LLMProvider`) covers OpenAI, Anthropic, Gemini, and arbitrary OpenAI-compatible endpoints with native Pydantic v2 validation and zero import cost on `--no-llm` runs.

### Alternative E: Silently Re-Weighting Normalized Scores When LLM Is Absent

*   **Pros:** Every criterion always emits a non-null `0.0–1.0` float regardless of configuration.
*   **Cons:** Produces misleading, incomparable scores across runs—for example, emitting `Accuracy: 0.90` from regex number-matching alone when negation flips or fabricated claims were never checked.
*   **Reason for Rejection:** Criteria lacking their minimum signal floor (`accuracy`, `relevance`, `payoff` without LLM) abstain (`normalized_score = None`, `status = "skipped"`) and surface explicit tier provenance instead of fabricating scores.

--------------------------------------------------------------------------------

## Additional Resources

*   [Short-Form Video Script Evaluation Framework](../../script%20evaluation%20for%20short%20video.md): Authoritative specification of the 11 evaluation criteria and metrics.
*   [Brainstorm RFC](./script_reviewer.md): Design review notes and resolved architectural decisions.
*   [pyproject.toml](../../pyproject.toml): Python 3.13 (`uv_build`) package configuration.

## v2 Extension: Optional ONNX `[ml]` Tier (Implemented in `0.2.0`)

*   **Schema & Models (`schema_version = "1.1.0"`):** Extended `Tier` to `Literal["core", "ml", "llm"]`, added `MLConfig` (`embedding_model="BAAI/bge-small-en-v1.5"`, `nli_model="Xenova/nli-deberta-v3-small"`, `chunk_size_words=120`, `chunk_overlap_words=20`, `top_k_chunks=3`) and `NLIScores`, and added `supports_ml: bool` to `EvaluatorMeta`.
*   **Lazy ONNX Backend (`src/script_reviewer/ml/`):** Added `MLBackend` protocol, pure-Python `chunk_text` and `cosine_similarity` helpers, and `OnnxMLBackend` (`fastembed` + `onnxruntime` + `tokenizers` + `huggingface-hub`, `max_length=512` truncation, dynamic `id2label` mapping) gated behind `[ml]` (`uv sync --extra ml`).
*   **Batched Context & Thread Offloading:** Extended `EvalContext` with lazy batched `hook_embedding`/`point_embeddings` and chunked `source_chunk_embeddings` + `top_source_chunks()`. `ScriptReviewer.aevaluate()` offloads CPU ONNX inference via `asyncio.to_thread()` concurrently with LLM judge passes and isolates `ml_error` failures without dropping core or LLM results.
*   **Upgraded Evaluators & CLI:** Added `evaluate_ml()` across `accuracy` (chunked NLI entailment + cosine baseline), `relevance` (source-chunk recall + semantic redundancy), `hook_effectiveness` (zero-shot NLI hook pattern), `payoff` (hook-to-body alignment + NLI entailment), `flow` (adjacent-point embedding similarity), and `ending_loop` (final-to-hook embedding similarity). Added CLI flags `--no-ml` and `--ml`.

## Future Improvements

*   **Additional Language Packs:** Introduce a `LanguagePack` protocol and non-English implementations (e.g., Spanish, French, Japanese) when a second concrete language is needed.
*   **Empirical Weight Calibration:** Calibrate per-metric normalization curves and `core`/`ml`/`llm` blending weights against a labeled dataset of human-reviewed short-form scripts.

--------------------------------------------------------------------------------

## Detailed Implementation Plan

### Per-Criterion Core Normalization & Judge Schema Specification

All core sub-metrics within a criterion are averaged equally (`mean`) unless marked `(diagnostic)`, which means `normalized_score=None` and excluded from the core average. All LLM integer ratings use `Field(ge=1, le=5)` and normalize via `likert_to_unit(r) = (r - 1) / 4.0`.

| Criterion | Core Sub-Metrics & Exact Normalization `(low, high, tolerance)` | Judge Output Pydantic Fields (nested under `criterion_id`) |
| :-- | :-- | :-- |
| `accuracy` | `number_date_overlap_ratio` (diagnostic) | `claims: list[str]`, `unsupported_claims: list[str]`, `fidelity_rating: int (1–5)`, `rationale: str` |
| `relevance` | `source_content_overlap` (diagnostic), `bigram_redundancy_ratio` (diagnostic) | `salience_rating: int (1–5)`, `filler_rating: int (1–5)`, `rationale: str` |
| `hook_effectiveness` | `hook_word_count`: `upper_bound_score(n, target=15, tolerance=10)`; `time_to_hook_s`: `upper_bound_score(t, target=3.0, tolerance=3.0)`; `is_question_hook` (diagnostic) | `scroll_stop_rating: int (1–5)`, `novelty_specificity_rating: int (1–5)`, `hook_pattern: Literal["question", "bold_claim", "contrarian", "curiosity_gap", "pattern_interrupt", "other"]`, `rationale: str` |
| `payoff` | `hook_has_question` (diagnostic), `hook_body_lexical_overlap` (diagnostic) | `promise_resolved: bool`, `payoff_rating: int (1–5)`, `rationale: str` |
| `flow` | `adjacent_point_jaccard` (`>=2` points, else skipped): `band_score(j, 0.10, 0.45, tolerance=0.25)`; `discourse_marker_ratio`: `band_score(r, 0.15, 0.60, tolerance=0.35)` | `logical_progression_rating: int (1–5)`, `narrative_arc_rating: int (1–5)`, `rationale: str` |
| `engagement` | `direct_address_per_100w`: `band_score(r, 1.5, 8.0, tolerance=4.0)`; `sentence_length_cv` (`>=2` sentences, else skipped): `band_score(cv, 0.25, 0.75, tolerance=0.35)` | `retention_interest_rating: int (1–5)`, `has_curiosity_gap: bool`, `rationale: str` |
| `ending_loop` | `has_cta` (`1.0` if matched else `0.5`, since loop endings may omit CTA); `final_line_complete` (`1.0` if final point `>=4` words and ends with `.`/`!`/`?`, else `0.3`) | `wrap_up_loop_rating: int (1–5)`, `feels_abrupt: bool`, `rationale: str` |
| `clarity` | `flesch_kincaid_grade`: `band_score(g, 4.0, 8.0, tolerance=4.0)`; `dale_chall_score`: `upper_bound_score(s, 7.5, tolerance=3.5)`; `difficult_word_ratio` (excluding numeric tokens): `upper_bound_score(r, 0.15, tolerance=0.15)`; `syllables_per_word`: `upper_bound_score(s, 1.6, tolerance=0.6)`; `max_breath_group_words`: `upper_bound_score(n, 20, tolerance=12)` | `comprehension_rating: int (1–5)`, `rationale: str` |
| `pacing` | `estimated_duration_s` (at midpoint of `config.wpm_range`): `band_score(s, min_dur, max_dur, tolerance=15.0)`; `max_point_share` (`>=2` points, else skipped): `upper_bound_score(share, 0.55, tolerance=0.30)`; `total_words` (diagnostic) | `pacing_consistency_rating: int (1–5)`, `rationale: str` |
| `spoken_naturalness` | `contraction_per_100w`: `lower_bound_score(r, target=1.5, tolerance=1.5)`; `avg_clause_words`: `band_score(w, 6.0, 14.0, tolerance=8.0)`; `tongue_twister_density` (adjacent sibilant/3+ consonant-cluster pairs per 100w): `upper_bound_score(d, 2.0, tolerance=4.0)` | `conversational_tone_rating: int (1–5)`, `rationale: str` |
| `visualizability` | `visual_cue_per_100w`: `lower_bound_score(r, target=3.0, tolerance=3.0)` | `broll_density_rating: int (1–5)`, `visual_alignment_rating: int (1–5)`, `rationale: str` |

### Target Files to Create/Modify (4 Incremental Phases)

#### Phase 1: Packaging, Core Models, Scoring, English Module & Context

*Checkpoint:* `uv sync --extra all-providers --group dev && uv run pytest tests/test_models_and_context.py && uv run ruff check src tests && uv run mypy src`

##### 1. `pyproject.toml` (Modify)
*   **Type / Scope**: Build & Dependency Configuration (`uv_build`, Python `>=3.13`)
*   **Proposed Changes**: Add core dependencies (`pydantic>=2.10`, `pydantic-ai-slim>=1.0,<2.0`, `typer>=0.15`, `rich>=13.9`, `textstat>=0.7`). Define `[project.optional-dependencies]` extras: `openai = ["pydantic-ai-slim[openai]>=1.0,<2.0"]`, `anthropic = ["pydantic-ai-slim[anthropic]>=1.0,<2.0"]`, `google = ["pydantic-ai-slim[google]>=1.0,<2.0"]`, and `all-providers = ["script-reviewer[openai,anthropic,google]"]`. Define PEP 735 `[dependency-groups]` `dev = ["pytest>=8.3", "pytest-asyncio>=0.25", "pytest-cov>=6.0", "ruff>=0.9", "mypy>=1.14"]`. Configure `[tool.pytest.ini_options]` (`asyncio_mode = "auto"`), `[tool.ruff]`, and `[tool.mypy]` with `[[tool.mypy.overrides]]` (`module = ["textstat", "textstat.*"]`, `ignore_missing_imports = true`). Point `[project.scripts]` directly to `script-reviewer = "script_reviewer.cli:main"`.

##### 2. `src/script_reviewer/exceptions.py` (Create)
*   **Type / Scope**: Typed Exception Hierarchy
*   **Proposed Changes**: Define `ScriptReviewerError`, `UnsupportedLanguageError`, and `ProviderConfigurationError`.

##### 3. `src/script_reviewer/models.py` (Create)
*   **Type / Scope**: Pydantic v2 Data Contracts
*   **Proposed Changes**: Define `RUBRIC_VERSION = "1.0.0"`, literals (`Tier = Literal["core", "llm"]`, `CriterionCategory`, `CriterionStatus`, `ProviderName`, `StructuredOutputMode`), and validated models (`ScriptInput`, `EvaluationConfig`, `LLMConfig` with `SecretStr` API key, `MetricValue`, `CriterionResult`, `LLMCallTelemetry`, `EvaluationReport` with `@computed_field` counts, `EvaluatorMeta`, and `JudgeSpec`). Validate non-empty stripped `hook`, `points` with `min_length=1` and non-empty stripped entries, and positive bounds on duration, WPM, `timeout_seconds`, `max_tokens`, and `max_retries >= 0`.

##### 4. `src/script_reviewer/protocols.py` (Create)
*   **Type / Scope**: Structural Interfaces (`typing.Protocol`)
*   **Proposed Changes**: Define `LLMProvider` (`async def complete_structured(system_prompt, user_prompt, response_model) -> tuple[T, LLMCallTelemetry]`) and `Evaluator` (`meta`, `evaluate_core`, `judge_spec`, `combine`).

##### 5. `src/script_reviewer/scoring.py` (Create)
*   **Type / Scope**: Normalization & Blending Math
*   **Proposed Changes**: Implement pure scoring functions: `band_score(value, low, high, tolerance)`, `upper_bound_score(value, target, tolerance)`, `lower_bound_score(value, target, tolerance)`, `likert_to_unit(rating: int)` (`(rating - 1) / 4.0` clamped to `[0.0, 1.0]`), and `weighted_blend(pairs: list[tuple[float, float]]) -> float`.

##### 6. `src/script_reviewer/languages/__init__.py` & `src/script_reviewer/languages/en.py` (Create)
*   **Type / Scope**: English Constants & Readability Helpers
*   **Proposed Changes**: `languages/__init__.py` provides `validate_language(locale: str) -> str` normalizing `en-*` to `"en"` and raising `UnsupportedLanguageError` otherwise. `languages/en.py` holds `DEFAULT_WPM_RANGE = (130.0, 160.0)`, English contractions, direct-address pronouns, discourse markers, CTA phrases, curated visual-cue/concrete-action keywords, and `textstat` wrappers (Flesch-Kincaid, Dale-Chall, difficult words excluding numeric tokens, syllable count).

##### 7. `src/script_reviewer/context.py` (Create)
*   **Type / Scope**: Immutable Lazy-Memoized `EvalContext`
*   **Proposed Changes**: Implement `@dataclass(frozen=True)` (without `slots=True`) `EvalContext(script: ScriptInput)` with `@cached_property` accessors strictly for shared primitives: `hook_words`, `point_words`, `full_text`, `full_words`, and `sentences`.

##### 8. `tests/conftest.py` & `tests/test_models_and_context.py` (Create)
*   **Type / Scope**: Shared Fixtures & Phase 1 Unit Tests
*   **Proposed Changes**: `conftest.py` provides `FakeLLMProvider` (offline `LLMProvider` recording prompts/schemas and returning deterministic structured outputs or simulating errors) and golden `ScriptInput` fixtures (35s baseline script, hallucinated-number script, 90s over-length script, single-point script, script without `source_text`). `test_models_and_context.py` verifies `ScriptInput` validation, `UnsupportedLanguageError`, `EvalContext` memoization, `SecretStr` redaction, and `scoring.py` boundary math.

---

#### Phase 2: 11 Independent Evaluators & Registry

*Checkpoint:* `uv run pytest tests/test_models_and_context.py tests/test_evaluators_core.py && uv run ruff check src tests && uv run mypy src`

##### 9. `src/script_reviewer/evaluators/__init__.py` (Create)
*   **Type / Scope**: Declarative Evaluator Registry
*   **Proposed Changes**: Register all 11 evaluator instances in `EVALUATOR_REGISTRY: dict[str, Evaluator]` in framework order (`accuracy` through `visualizability`) and expose `resolve_evaluators(only: list[str] | None, exclude: list[str]) -> list[Evaluator]` raising `ValueError` on unknown criterion IDs.

##### 10–20. `src/script_reviewer/evaluators/{accuracy,relevance,hook_effectiveness,payoff,flow,engagement,ending_loop,clarity,pacing,spoken_naturalness,visualizability}.py` (Create)
*   **Type / Scope**: 11 Stateless Criterion Evaluators (zero cross-evaluator imports, zero LLM SDK imports)
*   **Proposed Changes**: Implement each evaluator's `meta`, `evaluate_core`, `judge_spec` (with exact Pydantic output models from the specification table above), and `combine` (applying exact blending weights and abstention rules for `accuracy`, `relevance`, and `payoff`). Keep single-consumer helpers (e.g., regex number/date extraction in `accuracy.py`, consonant/sibilant cluster regex in `spoken_naturalness.py`) inside their owning module.

##### 21. `tests/test_evaluators_core.py` (Create)
*   **Type / Scope**: Phase 2 Evaluator Unit Tests
*   **Proposed Changes**: Test all 11 evaluators' deterministic metrics, normalization outputs, edge cases (`len(points) == 1`, `len(sentences) == 1`, missing `source_text`), blending weights with mocked judge outputs, and abstention behavior (`accuracy`, `relevance`, `payoff` returning `normalized_score=None`, `status="skipped"` without LLM).

---

#### Phase 3: Providers, Two-Pass Coordinator & Orchestrator

*Checkpoint:* `uv run pytest tests/test_providers.py tests/test_coordinator_and_orchestrator.py && uv run ruff check src tests && uv run mypy src`

##### 22. `src/script_reviewer/providers/__init__.py` (Create)
*   **Type / Scope**: Provider Factory & Environment Resolution
*   **Proposed Changes**: Implement `resolve_llm_config(...)` applying precedence (explicit kwargs/flags > `SCRIPT_REVIEWER_*` env vars > vendor env vars in order `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`), returning `None` when unconfigured and raising `ProviderConfigurationError` (naming the missing key, `base_url`, or optional extra) when explicitly requested with missing prerequisites. Never fall back to `OPENAI_API_KEY` for `openai_compatible`; warn on non-TLS non-localhost `base_url`. `build_llm_provider(config)` lazily imports `PydanticAILLMProvider`.

##### 23. `src/script_reviewer/providers/pydantic_ai.py` (Create)
*   **Type / Scope**: Multi-Provider LLM Adapter (`pydantic-ai-slim>=1.0,<2.0`)
*   **Proposed Changes**: Implement `PydanticAILLMProvider` constructing explicit provider/model objects (`OpenAIProvider`/`OpenAIChatModel`, `AnthropicProvider`/`AnthropicModel`, `GoogleProvider`/`GoogleModel`) so explicit `config.api_key` is always respected without mutating `os.environ`. Support `structured_output_mode` (`auto` tries native/tool output then falls back to `PromptedOutput`, caching the working mode on the instance), pass `max_tokens`, `timeout`, and optional `temperature` (omitted when `None`), extract `usage.input_tokens`, `usage.output_tokens`, `usage.requests - 1` retries, and `latency_ms`, and redact `api_key` from any caught exception string.

##### 24. `src/script_reviewer/coordinator.py` (Create)
*   **Type / Scope**: Two-Pass Bundled LLM Judge Coordinator
*   **Proposed Changes**: Implement `JudgeCoordinator(provider, config)`. Partition active `JudgeSpec`s into `source_grounded` (`accuracy`, `relevance`) and `script_craft` (remaining up to 9). Build per-pass wrapper models via `pydantic.create_model` nesting each `output_model` under its `criterion_id` field. Estimate `source_text` tokens (`len(source_text) // 4` or `0` if `None`), warn above `12,000` tokens, and enforce `config.max_source_text_tokens` (`truncate` or `fail`). Wrap untrusted inputs in `<source_text>`, `<hook>`, and `<points>` delimiters. Execute passes concurrently via `asyncio.gather()`. On bundled validation failure after retries, salvage valid per-criterion sub-objects from raw JSON (or retry only failing criterion IDs) and isolate transport/auth failures so deterministic metrics remain intact.

##### 25. `src/script_reviewer/orchestrator.py` (Create)
*   **Type / Scope**: Main Orchestrator (`ScriptReviewer`)
*   **Proposed Changes**: Implement `ScriptReviewer(config=None, llm_config=None, llm_provider=None)` with `async def aevaluate(script: ScriptInput) -> EvaluationReport` and sync `def evaluate(script: ScriptInput) -> EvaluationReport` (raising `RuntimeError` instructing callers to use `aevaluate()` if already inside an active event loop). Validates language, builds `EvalContext`, runs selected evaluators' `evaluate_core`, invokes `JudgeCoordinator` when a provider is configured, runs `combine()`, and computes unweighted `overall_score` over non-`None` criteria.

##### 26. `tests/test_providers.py` & `tests/test_coordinator_and_orchestrator.py` (Create)
*   **Type / Scope**: Phase 3 Unit & Integration Tests
*   **Proposed Changes**: `test_providers.py` tests env-var precedence, multi-key tie-breaking, `openai_compatible` missing `base_url` / non-forwarding of `OPENAI_API_KEY`, explicit `api_key` model construction, secret redaction, and `PromptedOutput` fallback. `test_coordinator_and_orchestrator.py` tests two-pass prompt isolation (no `source_text` in `script_craft`), `source_text=None` skipping Pass 1 with zero provider calls, `max_source_text_tokens` truncation/failure, per-criterion salvage on partial JSON failure, fault isolation on provider error, and sync/async parity.

---

#### Phase 4: CLI, Public Package Exports & Documentation

*Checkpoint:* `uv run pytest --cov=script_reviewer && uv run ruff check src tests && uv run mypy src && uv build`

##### 27. `src/script_reviewer/cli.py` (Create)
*   **Type / Scope**: Command-Line Interface (`typer` + `rich`)
*   **Proposed Changes**: Export `app: typer.Typer` and `main()`. Accept optional `INPUT_FILE` (`.json`) or `stdin` parsed via `ScriptInput.model_validate_json()`, plus `--source-file`, `--duration`, `--wpm`, `--only`, `--exclude`, `--no-llm`, `--provider`, `--model`, `--base-url`, `--verbose`/`--raw`, `--criterion`, and `--format table|json`. Render compact normalized-score table by default, expand raw metrics on `--verbose`/`--raw`/`--criterion`, print valid JSON on `--format json`, route all warnings/errors to `stderr`, and exit `0` (success), `1` (runtime provider error: `any(t.error is not None for t in report.llm_telemetry)`), or `2` (invalid input/config).

##### 28. `src/script_reviewer/__init__.py` (Modify)
*   **Type / Scope**: Package Public API & Logging Setup
*   **Proposed Changes**: Attach `logging.NullHandler()` to `logging.getLogger("script_reviewer")`. Re-export public API (`ScriptReviewer`, `ScriptInput`, `EvaluationConfig`, `LLMConfig`, `EvaluationReport`, `CriterionResult`, `MetricValue`, `EVALUATOR_REGISTRY`) without eagerly importing `typer`, `rich`, or `pydantic_ai`.

##### 29. `README.md` (Modify)
*   **Type / Scope**: User Documentation
*   **Proposed Changes**: Document installation (`uv`), provider extras (including `[openai]` for `openai_compatible`), CLI usage examples, Python sync/async API examples, input JSON schema, external API privacy boundary, and score/status interpretation.

##### 30. `tests/test_cli.py` (Create)
*   **Type / Scope**: Phase 4 CLI Tests (`typer.testing.CliRunner`)
*   **Proposed Changes**: Test JSON file and `stdin` inputs, `--source-file` override, `--no-llm`, `--only`/`--exclude` precedence, `--verbose` and `--criterion` expansion, `--format json` producing valid JSON on `stdout` with warnings on `stderr`, and exit codes `0`, `1`, and `2`.

### Verification Plan

*   **Dependency & Build Check**: `uv sync --extra all-providers --group dev` and `uv build` succeed on Python 3.13 with zero errors and zero `torch`, `spaCy`, `wordfreq`, or `pyyaml` dependencies.
*   **Unit & Integration Tests**: `uv run pytest` passes offline with no network calls using `FakeLLMProvider` and golden fixtures.
*   **Static Analysis & Linting**: `uv run ruff check src tests` and `uv run mypy src` pass with zero errors.
*   **Test Coverage Requirement**: `>=85%` line coverage across `src/script_reviewer/` (`uv run pytest --cov=script_reviewer`).
*   **CLI Smoke Check**: `printf '{"hook":"Stop doing this.","points":["Point one explains why.","Point two shows the fix."]}' | uv run script-reviewer --no-llm --format json` exits `0` with valid JSON on `stdout` and no library `stdout` pollution.

--------------------------------------------------------------------------------

<!-- Provenance: Indicates initial structural drafting via EGM. -->

*Drafted with EGM*
