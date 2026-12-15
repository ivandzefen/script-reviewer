# Short-Form Video Script Reviewer (`script-reviewer`)

* **Author:** ivan
* **Date:** 2026-12-13
* **Status:** Historical Brainstorm RFC — superseded by implemented v2 (`0.2.0`) in [script_reviewer_design.md](./script_reviewer_design.md) and [design_and_verification.md](../design_and_verification.md) (including the optional ONNX `[ml]` extra).

## Overview

`script-reviewer` is a Python 3.13 library and CLI tool that evaluates English short-form video scripts (targeting 30–45 second vertical shorts) against the 11 criteria defined in `script evaluation for short video.md`: Accuracy, Relevance, Hook Effectiveness, Payoff, Flow, Engagement, Ending & Loop Strength, Clarity, Pacing & Duration Fit, Spoken Naturalness, and Visualizability.

Callers supply pre-split input (`hook`, `points`, and optional `source_text`, plus optional target duration and speaking-rate overrides). Each evaluator is defined independently so criteria can be tested, selected, or extended in isolation, while the main orchestrator bundles API-backed LLM-as-a-Judge calls to avoid paying repeated prompt overhead. Pure-Python heuristics ship in the base install, optional local ML models live behind a `[ml]` extra (deferred to v2 behind tier-aware seams), and LLM judging supports any OpenAI-compatible endpoint alongside major providers (OpenAI, Anthropic/Claude, Google/Gemini). Both the CLI and Python API surface normalized scores first, with raw metrics and diagnostics accessible on demand.

## Analysis

### 1. Spec Drift and Metric Classification Gaps

Comparing Section 2 and Section 3 of `script evaluation for short video.md` surfaces three inconsistencies that must be reconciled before implementation:
* **Engagement** lists "emotional valence and intensity shifts" in Section 2, but drops it in Section 3.
* **Ending & Loop Strength, Clarity, Pacing & Duration Fit, and Visualizability** list no LLM-as-a-Judge metrics in Section 2, yet Section 3 adds LLM ratings to all four.
* **Hook Effectiveness** leaves "novelty and specificity score" untagged in Section 2, then assigns it to LLM-as-a-Judge in Section 3.

In addition, Section 3's "Deterministic / Model-Based" column mixes cheap pure-Python math with hard NLP tasks that cannot be solved accurately with regex or simple rules:
* **Key-point recall & fluff ratio (Relevance)** and **QA resolution check (Payoff)** are semantic tasks, not deterministic rules.
* **Hook pattern classification** only detects `question` reliably with regex; `bold claim`, `contrarian take`, `curiosity gap`, and `pattern interrupt` require zero-shot NLI (`[ml]`) or an LLM.
* **Named entity exact match (Accuracy)**, **active-to-passive voice (Engagement)**, and **clause nesting depth (Spoken Naturalness)** require NER or POS/dependency parsing; regex approximations have high false-positive rates on short conversational scripts.
* **Concrete vs. abstract word ratio (Visualizability)** and **Dale-Chall / tongue-twister checks (Clarity / Naturalness)** require redistributable lexicons (e.g., Brysbaert concreteness ratings, CMUdict, word-frequency tables), whose licenses and wheel size must be verified.
* **Loop check via embedding similarity (Ending)** measures topic repetition rather than whether the final line flows rhetorically back into the hook.

### 2. Core Contradictions and Inventive Transforms

#### A. Independent Evaluator Definitions vs. Bundled LLM Cost vs. Judge Quality
* **Contradiction:** A 30–45s script is ~75–120 words (~150 tokens), whereas `source_text` can be thousands of words. Running 11 separate LLM calls multiplies `source_text` tokens by 11x. Conversely, cramming all 11 rubrics into one monolithic prompt causes score anchoring (halo effect), wastes context by feeding `source_text` to 9 criteria that do not need it, and increases JSON-schema failure rates on smaller OpenAI-compatible models.
* **Suggested Pattern (Inversion + Intermediary + Preliminary Action):** Keep evaluators free of LLM SDK calls. Each evaluator declares a typed `JudgeSpec` (rubric fragment, required input fields, structured output schema, and cognitive isolation group). A `JudgeCoordinator` compiles active specs into **two focused passes** by default:
  1. **Source-Grounded pass** (`Accuracy`, `Relevance`): receives `source_text` + `hook` + `points`.
  2. **Script-Craft pass** (the remaining 9 criteria): receives `hook` + `points` only (~150 input tokens).
  Format the immutable input block as a canonical shared prefix so providers that support prompt caching reuse it across passes. Any single evaluator can still run standalone through the same coordinator.
* **Secondary Trade-offs:** Execution indirection means stack traces point to the coordinator; merging schemas dynamically requires field-collision checks and partial-validation handling so one malformed criterion does not discard the rest of a pass.

#### B. Lightweight Base Install vs. ML/LLM Fidelity vs. Score Comparability
* **Contradiction:** Gating `[ml]` behind an optional extra and making LLM judging optional means the same script can run under different subsets of signals. Because `Accuracy` (and `Relevance`) cannot be verified credibly by pure-Python heuristics alone, emitting a 0–100 score from weak proxies or silently re-weighting an aggregate score misleads users and makes scores incomparable across runs.
* **Suggested Pattern (Segmentation + Beforehand Cushioning):** Tag every raw metric with its tier (`core`, `ml`, `llm`). Return a structured `CriterionResult` carrying `normalized_score: float | None`, `status` (`complete`, `degraded`, or `skipped`), `executed_tiers`, `skipped_tiers` (with explicit reasons like `ml_not_installed`, `llm_unconfigured`, `no_source_text`), and `coverage_ratio`. Define per-criterion minimum signal floors so criteria lacking required tiers abstain (`score=None`) instead of fabricating a score.
* **Secondary Trade-offs:** Callers handle nullable scores and richer result objects rather than bare floats; per-tier normalization curves require explicit calibration.

#### C. Evaluator Isolation vs. Redundant NLP and Embedding Compute
* **Contradiction:** Multiple evaluators need the same primitives—tokens, sentences, syllables, clauses, and embeddings. Computing them per evaluator repeats CPU/model work up to 5x and risks inconsistent counts (e.g., different word counts between Hook and Pacing); importing helpers between evaluators creates brittle cross-module coupling.
* **Suggested Pattern (Preliminary Action + Lazy Memoization):** Pass an immutable, lazy-memoized `EvalContext` into every evaluator. Derived text features and `[ml]` embeddings compute once on first access and never load if no active evaluator requests them. Enforce zero imports between evaluator modules.
* **Secondary Trade-offs:** Intermediate tokens/embeddings remain in memory for the duration of one evaluation; strict immutability is required so execution order never leaks side effects.

#### D. Broad Provider Portability vs. Structured-Output Reliability
* **Contradiction:** OpenAI, Anthropic, Gemini, and self-hosted OpenAI-compatible servers (vLLM, Ollama, OpenRouter) diverge in JSON-schema enforcement. Treating an API failure or malformed JSON response as fatal also discards already-computed deterministic and `[ml]` metrics.
* **Suggested Pattern (Extraction + Beforehand Cushioning):** Isolate provider calls behind a narrow `LLMProvider` protocol (reusing `pydantic-ai-slim` or thin optional vendor adapters rather than heavy all-in-one wrappers) with progressive structured-output negotiation (native schema -> tool-call schema -> prompted JSON with Pydantic validation and one-shot repair). Decouple heuristic/`[ml]` execution from LLM execution so API timeouts or 429s degrade to partial results with structured error diagnostics.
* **Secondary Trade-offs:** Fallback JSON repair can mask prompt regressions unless retry counts and raw diagnostics are logged in report metadata.

### 3. YAGNI Counter-Argument and Python 3.13 Realities

* **Scope risk (YAGNI):** A 30–45s script is ~70–120 words, and there is not yet empirical calibration proving that 22+ heuristic and local-ML sub-metrics correlate with human judgment. The strongest counter-argument to building all three tiers at once is that a **2-tier v1** (accurate pure-Python checks for timing, readability, and numeric consistency + bundled LLM-as-a-Judge for all semantic/narrative criteria) delivers most of the value immediately without multi-GB dependencies or fragile score-blending weights.
* **Python 3.13 & `uv` pitfalls for `[ml]`:**
  * Avoid `spaCy`: `thinc`/`blis`/Pydantic-v1 `confection` have persistent Python 3.13 wheel/build issues.
  * Avoid `torch` + `sentence-transformers` by default: `uv` pulls multi-GB CUDA wheels on Linux, and loading PyTorch + NLI models adds 2–6 GB RAM and 5–20s CLI cold-start latency.
  * When `[ml]` is built in v2, use **`onnxruntime` + `fastembed`** (prebuilt `cp313` wheels, ~100 MB footprint) and quantized ONNX NLI models, with sentence chunking + top-k retrieval over `source_text` so long articles do not silently truncate at 512 tokens.
* **Pure-Python libraries to reuse:** `pydantic` v2 (schemas + JSON output), `typer` + `rich` (CLI), `textstat` (Flesch-Kincaid, Dale-Chall), `cmudict` (accurate English syllables and phonetic tongue-twister checks), and `wordfreq` (multilingual Zipf frequency tables for jargon density).

### 4. CLI Ergonomics, Language Isolation, and Observability

* **Pre-split CLI input:** Passing multi-paragraph `source_text` and a list of `points` as raw shell flags is error-prone. Support JSON/YAML file or `stdin` input as the primary CLI interface, with optional overrides like `--source-file`, `--duration 30-45`, `--only`, and `--no-llm`. Make `source_text` optional so script-only checks run without dummy text.
* **"Expandable" without a UI:** Keep CLI output non-interactive and pipe-friendly. Default output prints a compact normalized-score table; raw metrics and reasoning expand via explicit flags (`--verbose`/`--raw`, `--criterion <name>`, `--format json`). Library callers receive a typed `EvaluationReport` with top-level normalized scores and nested `MetricValue` objects.
* **Language isolation without over-engineering:** Keep English-specific constants (WPM range, readability functions, contraction/discourse/concreteness wordlists, prompt templates) in a single `en` language module injected via `EvalContext`, and reject unsupported locales explicitly (`UnsupportedLanguageError`) rather than silently running English rules on non-English text.
* **Observability and hygiene:** Include `schema_version`, `script_reviewer` version, rubric/prompt version, LLM provider/model, token counts, latency, and retry counts in report metadata. Never `print()` to `stdout` from library code; route CLI warnings and progress to `stderr`.

### 5. Ideal Final Result (IFR)

Each of the 11 evaluators is authored and tested as a small, pure, transport-free module with zero cross-evaluator imports. The base package installs fast with zero heavy ML dependencies, executes deterministic checks in milliseconds, bundles LLM judge passes cleanly across any supported provider without wasting `source_text` tokens or corrupting judge accuracy, degrades transparently when `[ml]` or an LLM is unavailable, and exposes one consistent typed report to both Python callers and CLI users.

## Goals vs. Non-Goals

* **In-Scope Goals:**
  * Python 3.13 library API (sync + async) and `script-reviewer` CLI over a shared typed `EvaluationReport` schema.
  * Pre-split input contract (`hook`, `points`, optional `source_text`, configurable target duration defaulting to 30–45s and WPM defaulting to 130–160).
  * Independent definitions for all 11 criteria from `script evaluation for short video.md`, selectable individually or in subsets.
  * Bundled API-backed LLM-as-a-Judge orchestration supporting OpenAI-compatible endpoints plus OpenAI, Anthropic, and Google Gemini.
  * Pure-Python heuristics in core install, with tier-aware `EvalContext` seams ready for an optional ONNX-backed `[ml]` extra in v2 (degrading cleanly when absent).
  * Normalized scores in the default view, expandable to raw metrics, tier provenance, and diagnostics.
  * English-first implementation with language-specific rules isolated for future localization.
  * Git-tracked development with deterministic offline tests (mocked LLM transport and core-only vs. `[ml]` test matrix).

* **Out-of-Scope Non-Goals:**
  * Automatic script rewriting or generation.
  * Persistent storage, evaluation databases, or batch job history.
  * Web, desktop, or interactive TUI interfaces.
  * Non-English heuristic implementations in v1 (only the isolation seam is in scope).
  * Raw-text script segmentation (inputs arrive pre-split into `hook`, `points`, and `source_text`).

## Alternatives Weighed

* **11 independent LLM calls per script:** Rejected on cost and latency—resending a long `source_text` 11 times multiplies token spend and rate-limit exposure without improving script-craft judgments.
* **Single monolithic 11-criterion LLM prompt:** Rejected as default due to halo-effect score anchoring, sending `source_text` to 9 criteria that do not need it, and higher structured-output failure rates on smaller OpenAI-compatible models. Retained as an optional `--llm-bundle single` mode if desired.
* **Shipping `torch` + `sentence-transformers` + `spaCy` in `[ml]`:** Rejected due to Python 3.13 `spaCy` build failures, multi-GB Linux CUDA wheels under `uv`, and 5–20s CLI cold-start latency. `[ml]` is deferred to v2, where `onnxruntime` + `fastembed` will be used instead.
* **Using `litellm` as the core LLM transport:** Weighed against `pydantic-ai-slim` and thin optional vendor adapters; `litellm` has broad provider coverage but adds heavy transitive dependencies and noticeable CLI startup overhead.
* **Silently re-weighting normalized scores when `[ml]` or LLM is absent:** Rejected because it produces misleading, incomparable scores (especially for `Accuracy` and `Relevance`, where heuristics cannot detect hallucinations or negation flips).

## Key Decisions & Staging for Next Steps

The following decisions are locked in from the Goldfish review and carried forward into `/egm:egm-draft`:

1. **Phased `[ml]` Scope (2-Tier v1, ONNX `[ml]` in v2):** Ship v1 with two tiers—pure-Python deterministic core (`textstat`, `cmudict`, `wordfreq`, regex/timing checks) and bundled API-backed LLM-as-a-Judge—while preserving the tier-aware `EvalContext` and `CriterionResult` seams. Defer the optional `[ml]` extra to v2; when added, build it on `onnxruntime` + `fastembed` + quantized ONNX NLI (with `source_text` chunking) instead of `torch` or `spaCy`.
2. **LLM Provider Abstraction:** Wrap `pydantic-ai-slim` (with provider extras and OpenAI-compatible `base_url` support) behind a narrow `LLMProvider` protocol so evaluators never import vendor SDKs directly and core install/startup stays lightweight.
3. **2-Pass Bundled LLM Default:** Keep evaluators independent via declarative `JudgeSpec`s and default the `JudgeCoordinator` to **2 focused passes**—Source-Grounded (`Accuracy`, `Relevance` with `source_text`) and Script-Craft (the remaining 9 criteria with `hook` + `points` only)—with configurable `single` and `per-evaluator` modes and graceful partial-failure fallback.
4. **Canonical Scale (`0.0–1.0`) & Abstention Policy:** Normalize all criterion scores to `0.0–1.0` (higher is better) and pair every score with `status` (`complete` | `degraded` | `skipped`), `executed_tiers`, `skipped_tiers`, and `coverage_ratio`. Criteria missing required tiers (`Accuracy` and `Relevance` without LLM/`[ml]` or without `source_text`) return `normalized_score = None` (`skipped`) rather than fabricating a heuristic score.
5. **Authoritative Metric & CLI Contracts:** Use Section 3 of `script evaluation for short video.md` as the authoritative LLM-as-a-Judge coverage across all 11 criteria; handle Engagement's emotional shifts qualitatively inside its LLM rubric rather than as a separate deterministic metric. Accept pre-split input via JSON/YAML file or `stdin` (with `--source-file` override and optional `source_text`), display a compact normalized-score table by default, and expand raw metrics via `--verbose`/`--raw`, `--criterion`, and `--format json`.
6. **Language Isolation & Telemetry:** Isolate English-specific constants and lexicons in an `en` language module (raising `UnsupportedLanguageError` for unimplemented locales), include `schema_version`, rubric version, model ID, token counts, and latency in report metadata, and keep library code free of `stdout` prints.
