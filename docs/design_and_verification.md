# Design & Verification Document: `script-reviewer`

This document traces the full chain behind `script-reviewer`:

1. **Criteria for a Good Script** — what makes a 30–45 second vertical video script effective.
2. **Evaluation Logic & Method** — how each criterion is operationalized across deterministic pure-Python heuristics (`core`), optional local ONNX embeddings/NLI (`ml`), and bundled LLM-as-a-Judge rubrics (`llm`), plus normalization math and abstention/degradation rules.
3. **Verification** — how we verified correctness, resilience, and real-world judgment quality through static analysis, automated unit/integration tests, and live end-to-end testing against a real LLM endpoint.

---

## 1. Criteria for a Good Short-Form Video Script

Short-form vertical videos (TikTok, Reels, Shorts; 30–45 seconds by default, ~75–120 words at 130–160 WPM) are consumed in a high-distraction, single-listen feed. Unlike written articles, a strong script must earn attention in the first 1–3 seconds, stay faithful to its source material while compressing aggressively, sound natural when read aloud, and pair easily with visuals.

`script-reviewer` evaluates pre-split scripts consisting of:
- `hook`: the opening line (scroll-stop)
- `points`: an ordered list of supporting beats
- `source_text` *(optional)*: the underlying article, notes, or transcript

Across three pillars, we define **11 independent criteria** (from [script evaluation for short video.md](../script%20evaluation%20for%20short%20video.md)):

| Pillar | # | Criterion (`id`) | What "Good" Looks Like |
| :--- | :---: | :--- | :--- |
| **A. Content Fidelity & Relevance** | 1 | **Accuracy** (`accuracy`) | Every factual claim, number, and negation faithfully reflects `source_text` with zero hallucinations. |
| | 2 | **Relevance** (`relevance`) | Retains the highest-value takeaways from `source_text` while cutting boilerplate, tangents, and filler. |
| **B. Narrative Structure & Engagement** | 3 | **Hook Effectiveness** (`hook_effectiveness`) | Grabs attention in 1–3 seconds (<= 15 words) with a specific, non-cliché angle or scroll-stop pattern. |
| | 4 | **Payoff** (`payoff`) | Directly answers the question or fulfills the promise set up in the hook (no clickbait gap). |
| | 5 | **Flow** (`flow`) | Moves smoothly from hook into points and between beats without abrupt jumps or disconnected list items. |
| | 6 | **Engagement** (`engagement`) | Sustains momentum via curiosity gaps, direct audience address (`you`/`your`), and varied sentence rhythm. |
| | 7 | **Ending & Loop Strength** (`ending_loop`) | Closes cleanly with a takeaway, CTA, or seamless loop back to the hook rather than cutting off abruptly. |
| **C. Clarity, Speakability & Production** | 8 | **Clarity** (`clarity`) | Immediately understandable on a single spoken listen; avoids jargon walls and overlong unpunctuated breath groups. |
| | 9 | **Pacing & Duration Fit** (`pacing`) | Fits the target 30–45s runtime at 130–160 WPM without a single point dominating the body. |
| | 10 | **Spoken Naturalness** (`spoken_naturalness`) | Sounds conversational when read aloud (contractions, manageable clauses, low tongue-twister friction). |
| | 11 | **Visualizability** (`visualizability`) | Gives an editor concrete imagery, actions, and scene-change cues for B-roll ("show, don't tell"). |

---

## 2. Evaluation Logic & Method

### 2.1 System Architecture & Data Flow

Rather than hardcoding 11 separate LLM prompts (which repeats long `source_text` up to 11x) or cramming all 11 rubrics into one monolithic prompt (which causes halo-effect anchoring and schema failures on smaller models), `script-reviewer` separates **evaluator definitions** from **LLM execution**:

```mermaid
flowchart TD
    Input["ScriptInput (hook, points, optional source_text)"] --> Context["EvalContext (immutable, lazy-memoized words, sentences, batched embeddings, chunked source)"]
    Context --> Evaluators["11 Independent Evaluators (zero cross-imports)"]
    Evaluators --> Core["Tier 1: Pure-Python Core Metrics (<20ms)"]
    Evaluators --> ML["Tier 2: Optional Local ONNX [ml] (FastEmbed + quantized DeBERTa-v3 NLI via asyncio.to_thread)"]
    Evaluators --> Specs["Tier 3: Declarative JudgeSpecs (rubric + Pydantic schema)"]
    Specs --> Coord["JudgeCoordinator (two concurrent passes)"]
    Coord --> Pass1["Pass 1: source_grounded (accuracy, relevance) — receives source_text + script"]
    Coord --> Pass2["Pass 2: script_craft (9 criteria) — receives script only"]
    Pass1 --> Provider["LLMProvider (pydantic-ai-slim: OpenAI, Anthropic, Google, OpenAI-compatible)"]
    Pass2 --> Provider
    Core --> Combine["Per-Evaluator combine(): normalize, blend, degrade, or abstain"]
    ML --> Combine
    Provider --> Combine
    Combine --> Report["EvaluationReport v1.1.0 (0.0-1.0 scores, status, tiers, raw metrics, LLM telemetry)"]
```

Key architectural invariants:
- **Zero cross-evaluator imports**: Every evaluator in [src/script_reviewer/evaluators/](../src/script_reviewer/evaluators/) implements the stateless `Evaluator` protocol ([protocols.py](../src/script_reviewer/protocols.py)) with four methods: `evaluate_core`, `evaluate_ml`, `judge_spec`, and `combine`. Any single criterion or subset (`--only` / `--exclude`) runs cleanly in isolation.
- **Shared lazy primitives & chunked ML retrieval**: [EvalContext](../src/script_reviewer/context.py) memoizes canonical word tokenization, per-point tokens, sentence splits, batched `[hook, *points]` embeddings, and overlapping 120-word `source_text` chunks (`top_source_chunks` prevents 512-token NLI truncation).
- **Optional zero-bloat `[ml]` extra**: [ml/__init__.py](../src/script_reviewer/ml/__init__.py) and [ml/onnx.py](../src/script_reviewer/ml/onnx.py) lazily load `fastembed` and quantized ONNX NLI (`onnxruntime` + `tokenizers` + `huggingface-hub`) on first use without pulling `torch` or `spaCy`. When absent or disabled (`--no-ml`), `skipped_tiers["ml"]` records `ml_not_installed` or `ml_disabled` cleanly.
- **Language isolation**: All English lexicons, syllable counters, and offline Dale-Chall/Flesch-Kincaid functions live in [languages/en.py](../src/script_reviewer/languages/en.py). Non-English locales fail explicitly with `UnsupportedLanguageError` rather than silently producing invalid English readability scores.

### 2.2 Normalization Math

All criterion scores are mapped to **`[0.0, 1.0]`** where **higher is always better**, using pure functions in [scoring.py](../src/script_reviewer/scoring.py):

- `band_score(value, low, high, tolerance)`: `1.0` inside `[low, high]`, decaying linearly to `0.0` over `tolerance` outside the band.
- `upper_bound_score(value, target, tolerance)`: `1.0` when `value <= target`, decaying linearly to `0.0` over `tolerance` above `target`.
- `lower_bound_score(value, target, tolerance)`: `1.0` when `value >= target`, decaying linearly to `0.0` over `tolerance` below `target`.
- `likert_to_unit(rating)`: maps 1–5 integer judge ratings linearly via `(rating - 1) / 4.0` (`1 -> 0.0`, `3 -> 0.5`, `5 -> 1.0`).
- `weighted_blend(pairs)`: weighted mean clamped to `[0.0, 1.0]`.

### 2.3 Per-Criterion Measurement & Combination Matrix

| Criterion | Tier 1 (`core`) Deterministic Metrics | Tier 2 (`ml`) Optional ONNX Metrics | Tier 3 (`llm`) Judge Schema | Pass | Score When Complete | Behavior Without LLM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `accuracy` | `number_date_overlap_ratio` (diagnostic; preserves `%`, normalizes commas) | `source_semantic_similarity` (diagnostic), `nli_entailment_score` (chunked top-k) | `claims`, `unsupported_claims`, `fidelity_rating` (1–5) | `source_grounded` | `35% ml / 65% llm` (or `100% llm` without `[ml]`) | **Degraded** (NLI) with `[ml]`; **Abstains** (`skipped`, `None`) without `[ml]` |
| `relevance` | `source_content_overlap`, `bigram_redundancy_ratio` (diagnostic) | `source_key_chunk_recall`, `semantic_redundancy` | `salience_rating` (1–5), `filler_rating` (1–5) | `source_grounded` | `35% ml / 65% llm` (or `100% llm` without `[ml]`) | **Degraded** (recall/redundancy) with `[ml]`; **Abstains** without `[ml]` |
| `hook_effectiveness` | `hook_word_count` (<=15), `time_to_hook_s` (<=3.0s), `is_question_hook` | `zero_shot_hook_pattern` (NLI diagnostic) | `scroll_stop_rating`, `novelty_specificity_rating`, `hook_pattern` | `script_craft` | **50% core / 50% LLM** | **Degraded** (core mean) |
| `payoff` | `hook_has_question`, `hook_body_lexical_overlap` (diagnostic) | `hook_body_semantic_alignment`, `hook_payoff_nli_entailment` | `promise_resolved` (bool), `payoff_rating` (1–5) | `script_craft` | `35% ml / 65% llm` (or `100% llm` without `[ml]`) | **Degraded** (alignment/NLI) with `[ml]`; **Abstains** without `[ml]` |
| `flow` | `adjacent_point_jaccard` (0.10–0.45), `discourse_marker_ratio` (0.15–0.60) | `adjacent_point_semantic_similarity` (0.35–0.85) | `logical_progression_rating`, `narrative_arc_rating` | `script_craft` | `30% ml / 70% llm` (or `100% llm` without `[ml]`) | **Degraded** (`40% core / 60% ml`, or core mean) |
| `engagement` | `direct_address_per_100w` (1.5–8.0), `sentence_length_cv` (0.25–0.75) | — | `retention_interest_rating`, `has_curiosity_gap` (bool) | `script_craft` | 100% LLM | **Degraded** (core mean) |
| `ending_loop` | `has_cta` (1.0 / 0.5 baseline), `final_line_complete` (>=4 words + punctuation) | `final_to_hook_semantic_similarity` (diagnostic) | `wrap_up_loop_rating`, `feels_abrupt` (bool) | `script_craft` | 100% LLM | **Degraded** (core mean) |
| `clarity` | `flesch_kincaid_grade` (4–8), `dale_chall_score` (<=7.5), `difficult_word_ratio` (<=0.15), `syllables_per_word` (<=1.6), `max_breath_group_words` (<=20) | — | `comprehension_rating` (1–5) | `script_craft` | **50% core / 50% LLM** | **Degraded** (core mean) |
| `pacing` | `total_words`, `estimated_duration_s` (30–45s), `max_point_share` (<=0.55) | — | `pacing_consistency_rating` (1–5) | `script_craft` | **70% core / 30% LLM** | **Degraded** (core mean) |
| `spoken_naturalness` | `contraction_per_100w` (>=1.5), `avg_clause_words` (6–14), `tongue_twister_density` (<=2.0) | — | `conversational_tone_rating` (1–5) | `script_craft` | 100% LLM | **Degraded** (core mean) |
| `visualizability` | `visual_cue_per_100w` (>=3.0) | — | `broll_density_rating`, `visual_alignment_rating` | `script_craft` | 100% LLM (mean of 2 ratings) | **Degraded** (core mean) |

**Why this abstention & blending policy?**
1. **Honest abstention over proxy scores**: Lexical overlap cannot detect negation flips (`"doesn't cause"` vs `"causes"`), subtle hallucinations, or whether a hook's question was actually answered. Therefore `accuracy`, `relevance`, and `payoff` abstain (`normalized_score=None`, `status="skipped"`) whenever LLM judging is unavailable (and `accuracy`/`relevance` skip with `no_source_text` when `source_text` is omitted).
2. **Objective anchors stay anchored**: For `pacing` (70% core), `clarity` (50% core), and `hook_effectiveness` (50% core), objective measurements (exact speaking duration, breath groups, readability, hook word count) are grounded facts that an LLM cannot reliably compute by eye; blending prevents subjective drift.
3. **Semantic criteria use core heuristics as a degraded fallback**: For `flow`, `engagement`, `ending_loop`, `spoken_naturalness`, and `visualizability`, core heuristics are useful offline diagnostics (and power `degraded` mode under `--no-llm`), while the LLM judge carries the `complete` score when available.
4. **Transparent aggregation**: `EvaluationReport.overall_score` is the arithmetic mean of all non-null criterion scores, always paired with `evaluated_count`, `degraded_count`, and `skipped_count` so partial runs are never mistaken for full runs.

### 2.4 LLM Safety, Reliability & Provider Portability

Implemented in [coordinator.py](../src/script_reviewer/coordinator.py), [providers/__init__.py](../src/script_reviewer/providers/__init__.py), and [providers/pydantic_ai.py](../src/script_reviewer/providers/pydantic_ai.py):

- **Cognitive & token isolation**: `source_grounded` and `script_craft` run concurrently via `asyncio.gather`. `script_craft` never receives `<source_text>`, cutting token cost on long articles and preventing source-text anchoring.
- **Prompt injection defense**: Untrusted script and source strings are XML-escaped (`&`, `<`, `>`) before interpolation into `<source_text>`, `<hook>`, and `<points>` tags, paired with a system prompt instructing the judge to ignore embedded instructions.
- **Source token budgeting**: `source_text` is estimated deterministically (`len(text) // 4`), warned above 12k tokens, and handled at `max_source_text_tokens` (default 32k) according to `source_text_overflow` (`"truncate"` or `"fail"`).
- **Fault isolation & partial salvage**: A failure in one pass never cancels the other pass or discards core metrics. If a bundled structured-output validation error contains valid JSON sub-objects for some criteria, `_try_salvage_from_error` scans with `json.JSONDecoder().raw_decode` to salvage valid criteria while degrading only the failed ones.
- **Progressive structured-output fallback**: In `structured_output_mode="auto"`, if an OpenAI-compatible server rejects native/tool structured output with a capability error, `PydanticAILLMProvider` automatically retries in `PromptedOutput` mode.
- **Secret hygiene**: API keys use Pydantic `SecretStr`, are redacted from raised exception strings, and `OPENAI_API_KEY` / `SCRIPT_REVIEWER_BASE_URL` are strictly isolated so vendor keys are never forwarded to arbitrary `openai_compatible` endpoints.

---

## 3. Verification: How We Verified the Evaluator Works as Intended

Verification was conducted across four layers: static analysis, automated offline unit/integration tests, adversarial/edge-case bug hardening, and live end-to-end testing against a real LLM endpoint.

### 3.1 Static Analysis & Type Safety

- **`ruff check src tests`**: Passes with 0 warnings/errors across rules `E`, `F`, `I`, `UP`, `B`, `SIM` (Python 3.13 target).
- **`mypy src` (`strict = true`)**: Passes with 0 issues across all 27 source files.

### 3.2 Automated Offline Test Suite (45 Tests, 89% Coverage)

All tests run deterministically offline in <2 seconds via `uv run pytest --cov=script_reviewer` using `FakeLLMProvider` and `FakeMLBackend` ([tests/conftest.py](../tests/conftest.py)) alongside golden script fixtures (`baseline_script`, `hallucinated_number_script`, `over_length_script`, `single_point_script`, `no_source_script`).

| Test Module | Tests | What Is Verified |
| :--- | :---: | :--- |
| [test_models_and_context.py](../tests/test_models_and_context.py) | 6 | `ScriptInput` whitespace/empty validation, BCP-47 locale normalization and `UnsupportedLanguageError`, `EvaluationConfig` range bounds, `LLMConfig` secret redaction & `base_url` enforcement, `EvalContext` lazy memoization & immutability, all `scoring.py` boundary curves. |
| [test_evaluators_core.py](../tests/test_evaluators_core.py) | 10 | Registry completeness (all 11 IDs) and `--only`/`--exclude` filtering; abstention (`accuracy`, `relevance`, `payoff`) vs degradation (remaining 8) without LLM/ML; hallucinated number detection (`0.0` overlap); `%` vs plain number distinction (`12%` != `12`); `pacing` high score on 35s baseline vs low score on 90s script; single-point edge cases (`insufficient_points`); missing `source_text` skipping fidelity; word-boundary matching in `flow` & `ending_loop`; breath-group preservation of hyphens/decimals in `clarity`; digraph/dental-fricative false-positive prevention in `spoken_naturalness`. |
| [test_ml_tier.py](../tests/test_ml_tier.py) | 6 | Overlapping `chunk_text` and pure-Python `cosine_similarity`; batched `EvalContext` embedding caching (2 calls total); offline ML-only scoring of `accuracy`, `relevance`, `payoff`, `flow`, `hook_effectiveness`, and `ending_loop`; full 3-tier (`core` + `ml` + `llm`) blending; graceful `ml_not_installed` degradation vs strict `ProviderConfigurationError`; runtime `ml_error` fault isolation. |
| [test_coordinator_and_orchestrator.py](../tests/test_coordinator_and_orchestrator.py) | 8 | Two-pass prompt isolation (`<source_text>` present in `source_grounded`, absent in `script_craft`); full 11-criterion run; `no_source_text` skipping Pass 1 with 0 source LLM calls; `source_text` truncation and `fail` overflow policy; partial-validation JSON salvage (including exceptions with surrounding non-JSON braces); failure telemetry attribution (`provider`, `model`, `latency_ms`); XML tag-breakout escaping for prompt injection; sync `evaluate()` wrapper and active-event-loop `RuntimeError` guard. |
| [test_providers.py](../tests/test_providers.py) | 10 | Unconfigured `None` fallback; vendor env tie-breaking (`OPENAI` > `ANTHROPIC` > `GEMINI`); explicit provider missing-key error; `openai_compatible` never forwarding `OPENAI_API_KEY` + non-TLS warning; `SCRIPT_REVIEWER_BASE_URL` not leaking to `openai` + rejecting explicit `base_url` on non-compatible providers; case-insensitive `SCRIPT_REVIEWER_PROVIDER`; explicit model construction for OpenAI/Anthropic/Google; `auto -> prompted` fallback on capability error; capability-error filter; `_wrap_output_type` modes (`native`, `tool`, `prompted`, `auto`); secret redaction on raised exceptions. |
| [test_cli.py](../tests/test_cli.py) | 5 | File and piped `stdin` input; `--source-file` override; `--only`/`--exclude`; `--no-llm`, `--no-ml`, and `--no-ml`/`--ml` conflict exit `2`; `--format json` stdout cleanliness (`schema_version=1.1.0`); Rich table and `--criterion` detail expansion; fast-fail validation of invalid `--criterion` *before* invoking LLM providers; directory/bad-duration/bad-JSON/unsupported-language exit code `2`; runtime LLM error exit code `1` with degraded partial JSON output. |

### 3.3 Live End-to-End Verification on a Real Script

To verify end-to-end behavior beyond mocks (real HTTP transport, OpenAI-compatible structured output, token counts, latency, and judge rubric quality), we ran the CLI against a live OpenAI-compatible server (`http://192.168.45.98:8003/v1`, serving `qwen4-35b-a3b`) on an 89-word short-form script summarizing a 5-show adventure anime article (*Samurai Champloo*, *Kino's Journey*, *Nadia: The Secret of Blue Water*, *Dragon Ball*, *One Piece*).

**Command executed:**
```bash
script-reviewer anime_script.json \
  --provider openai_compatible \
  --base-url http://192.168.45.98:8003/v1 \
  --model qwen4-35b-a3b \
  --format json
```

**Execution telemetry:**
- Exit code: `0` (`evaluated_count=11`, `degraded_count=0`, `skipped_count=0`, `retries=0`)
- `script_craft` pass: `20.31s`, `2,037` input tokens, `1,538` output tokens
- `source_grounded` pass: `42.65s`, `1,685` input tokens, `1,560` output tokens
- Total wall-clock time: `~43s` (confirming both passes ran concurrently)
- Non-TLS warning emitted cleanly to `stderr` without corrupting JSON on `stdout`

**Results & Qualitative Sanity Check (Overall Score: `0.62`):**

| Criterion | Score | Core Signal | LLM Signal | Alignment with Human Editorial Judgment |
| :--- | :---: | :--- | :--- | :--- |
| `accuracy` | **1.00** | No numeric drift | `5/5`, 0 unsupported claims | **Accurate.** Every claim matched the source text; the judge even noted that the *Samurai Champloo* title/names were inferred from the truncated opening excerpt without distortion. |
| `relevance` | **0.88** | 71.4% content overlap, 0% bigram redundancy | `salience=4`, `filler=5` | **Accurate.** Correctly verified all 5 shows were retained and `"Recommended For You"` boilerplate was stripped, while docking 1 point on salience for omitting distinctive analytical angles (e.g., Kino's detachment, Toriyama's humor). |
| `pacing` | **0.85** | 89 words (~36.8s at 145 WPM), max point share 23.1% | `pacing_consistency=3` | **Accurate.** Objective duration fits 30–45s well, while the judge appropriately noted the flat equal-length listicle beat structure. |
| `visualizability` | **0.75** | 2.25 visual cues / 100w | `broll=4`, `alignment=4` | **Accurate.** Named anime series give editors abundant clip options, though abstract phrases ("liberty and morality") require visual inference. |
| `clarity` | **0.69** | FK grade `10.61`, Dale-Chall `8.45`, max breath `17` words | `comprehension=4` | **Accurate.** Easy to follow on one listen, with core metrics flagging slightly dense proper-noun/abstract vocabulary. |
| `hook_effectiveness` | **0.56** | 11 words (~4.55s at 145 WPM), question=true | `scroll_stop=3`, `novelty=2` (`question`) | **Accurate.** Functional opener, but a generic question template with no specific visual or title hook. |
| `payoff` | **0.50** | Question in hook, 42.9% lexical overlap | `promise_resolved=false`, `payoff=3` | **Accurate.** The hook asks *what makes* a journey matter more than the destination, but the points mostly list plot summaries instead of stating a unifying answer. |
| `engagement` | **0.50** | 0 direct address (`you`/`your`), sentence CV `0.20` | `retention=3`, `curiosity_gap=true` | **Accurate.** Recognizable titles hold mild interest, but zero audience address and flat enumeration limit retention. |
| `spoken_naturalness` | **0.50** | 0 contractions, avg clause `4.88`w, twister `3.37`/100w | `conversational_tone=3` | **Accurate.** Reads like written listicle summaries rather than spoken commentary. |
| `flow` | **0.38** | Adjacent Jaccard `0.014`, 0% discourse markers | `progression=3`, `arc=2` | **Accurate.** Jumps abruptly from hook into 5 parallel self-contained items with no transitions or escalation. |
| `ending_loop` | **0.25** | `has_cta=false`, `final_line_complete=true` | `wrap_up_loop=2`, `feels_abrupt=true` | **Accurate.** Stops immediately after the 5th list item with no closing takeaway, CTA, or loop back to the hook. |

**Real-world defect caught by the live run:**
Executing against the live endpoint surfaced a `PydanticAIDeprecationWarning` (`AgentRunResult.usage` changed from a method to a property in `pydantic-ai-slim`), which had been masked by the test mock. This was immediately fixed in [pydantic_ai.py](../src/script_reviewer/providers/pydantic_ai.py) and verified with the full test suite.

#### Live Run 2: Iceland First-Time Visitor Script (Under-Length Travel Script)

To verify that the evaluator generalizes across domains and detects different failure modes (under-length pacing, slow hook, brochure prose), we ran the same live endpoint (`qwen4-35b-a3b` @ `http://192.168.45.98:8003/v1`) on a 55-word script distilled from a multi-region Iceland travel guide (`source_text` ~5,144 input tokens):

- **Execution telemetry:** Exit code `0` (`evaluated_count=11`, `degraded_count=0`, `skipped_count=0`, `retries=0`); `script_craft` `12.17s` (1,983 in / 1,520 out tokens), `source_grounded` `63.51s` (5,144 in / 938 out tokens).
- **Overall Score:** **`0.58`** (`0.5776`)

| Criterion | Score | Core Signal | LLM Signal | Editorial Alignment |
| :--- | :---: | :--- | :--- | :--- |
| `accuracy` | **1.00** | No numeric drift | `5/5`, 0 unsupported | Accurately verified Ring Road vs. compact South Iceland, attraction/tour concentration, and day-trip vs. 2–3 day pacing. |
| `clarity` | **0.80** | FK `8.72`, Dale-Chall `7.99`, max breath `13`w | `comprehension=4` | Plain and readable on one listen; flagged minor label shift between "South Iceland" and "the South Coast". |
| `relevance` | **0.75** | 88.9% source overlap, 0% bigram redundancy | `salience=3`, `filler=5` | Zero filler; noted it captures one core recommendation but drops the Gallup survey backing and broader regional/attraction context. |
| `visualizability` | **0.75** | `0.0` visual cues / 100w | `broll=4`, `align=4` | Iceland is inherently visual, though no concrete sights (waterfalls, black sand beaches, glaciers) are named. |
| `pacing` | **0.68** | `55` words (~`22.8s` at 145 WPM), max share `52.5%` | `pacing_consistency=3` | Correctly penalized undershooting the 30–45s runtime target (contrasting with the 36.8s anime script's `0.85`). |
| `payoff` | **0.50** | `0%` hook-body lexical overlap | `resolved=true`, `payoff=3` | Names the compact option, but drops the Ring Road comparison without naming specific sights. |
| `flow` | **0.50** | Adjacent Jaccard `0.083`, `50%` discourse markers | `prog=3`, `arc=3` | Logically ordered (where → how long), but flat with no escalation or callback. |
| `spoken_naturalness` | **0.50** | `0.0` contractions, avg clause `7.43`w, `0.0` twisters | `conversational_tone=3` | Flagged brochure-style phrasing ("highest concentration of the country's best-known attractions"). |
| `hook_effectiveness` | **0.38** | `15` words (~`6.2s` at 145 WPM) | `scroll=2`, `novelty=2` (`curiosity_gap`) | Correctly penalized a slow ~6.2s opening (`time_to_hook_s` score `0.0`) with generic documentary framing. |
| `engagement` | **0.25** | `0.0` direct address, sentence CV `0.14` | `retention=2`, `curiosity_gap=true` | Curiosity gap closes immediately, followed by flat facts with no stakes or viewer address. |
| `ending_loop` | **0.25** | `has_cta=false`, complete sentence | `wrap_up=2`, `feels_abrupt=true` | Trails off on a pacing footnote with no closing takeaway, CTA, or loop back to the Ring Road. |

#### Live v2 3-Tier Runs (`core` + Local ONNX `[ml]` + `qwen4-35b-a3b`)

Both scripts were re-verified end-to-end with the v2 (`0.2.0`) 3-tier pipeline (`--ml --provider openai_compatible --base-url http://192.168.45.98:8003/v1 --model qwen4-35b-a3b`) using cached `BAAI/bge-small-en-v1.5` embeddings and quantized `Xenova/nli-deberta-v3-small` NLI. Input scripts and full JSON reports are checked into [examples/](../examples/):

* **Anime script** ([anime_script.json](../examples/anime_script.json) → [anime_review.json](../examples/anime_review.json)): `overall_score = 0.61` (`11/11` complete, `0` retries, `~20s` total: `source_grounded` `8.29s` / 1,685 in / 1,212 out; `script_craft` `18.83s` / 2,037 in / 1,538 out).
* **Iceland script** ([iceland_script.json](../examples/iceland_script.json) → [iceland_review.json](../examples/iceland_review.json)): `overall_score = 0.59` (`11/11` complete, `0` retries, `~17s` total: `source_grounded` `6.04s` / 2,359 in / 944 out; `script_craft` `16.06s` / 1,983 in / 1,520 out).

| Criterion | Tiers | Anime v2 Score | Iceland v2 Score | Key v2 `[ml]` Signal Observed |
| :--- | :--- | :---: | :---: | :--- |
| `accuracy` | `core,ml,llm` | **0.66** | **0.85** | Chunked ONNX NLI (`0.50` anime vs `0.57` Iceland) + cosine (`0.68` / `0.72`); LLM `4/5` flagged `Samurai Champloo`/`Fuu`/`Jin` absent from truncated excerpt. |
| `relevance` | `core,ml,llm` | **0.92** | **0.84** | 100% source-chunk semantic recall on both scripts; pairwise point redundancy `0.58` on Iceland. |
| `hook_effectiveness` | `core,ml,llm` | **0.56** | **0.38** | Zero-shot NLI hook pattern (`question` / `bold_claim`, entailment `0.96`). |
| `payoff` | `core,ml,llm` | **0.50** | **0.59** | Hook-to-body semantic alignment (`0.61` Iceland) + local NLI payoff check (`0.49`). |
| `flow` | `core,ml,llm` | **0.56** | **0.65** | Adjacent-point embedding similarity (`0.58` Iceland) blended `30% ml / 70% llm`. |
| `engagement` | `core,llm` | **0.50** | **0.25** | — |
| `ending_loop` | `core,ml,llm` | **0.25** | **0.25** | Final-to-hook diagnostic cosine (`0.56` Iceland). |
| `clarity` | `core,llm` | **0.69** | **0.80** | — |
| `pacing` | `core,llm` | **0.85** | **0.68** | — |
| `spoken_naturalness` | `core,llm` | **0.50** | **0.50** | — |
| `visualizability` | `core,llm` | **0.75** | **0.75** | — |

---

## 4. Known Limitations & Next Verification Steps

1. **Human-labeled calibration**: Current weights and normalization thresholds (e.g., target WPM, Dale-Chall cutoffs, 70/30 pacing blend, 35/65 ML/LLM blends) are domain-calibrated rather than fit to a labeled dataset. Next step: evaluate a 30–50 script benchmark rated by human short-form editors and measure Spearman/Kendall rank correlation per criterion.
2. **Inter-model judge stability**: Running the same benchmark across OpenAI, Anthropic, Gemini, and open-weights models (`qwen4-35b-a3b`, `llama3.2`) will quantify judge variance and prompt sensitivity.
3. **Heuristic edge cases & localization**: Sentence splitting uses punctuation regexes (abbreviations like `"Dr."` or `"U.S."` can split sentences), and v2 (`0.2.0`) remains English-only. The optional local ONNX `[ml]` tier (`fastembed` + quantized DeBERTa-v3 NLI with chunked retrieval) is now implemented in v2 (`0.2.0`, `schema_version = "1.1.0"`).
