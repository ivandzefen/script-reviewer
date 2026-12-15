# script-reviewer

Python 3.13 library and CLI tool for evaluating short-form vertical video scripts (30–45 seconds by default) across the 11 criteria defined in [script evaluation for short video.md](script%20evaluation%20for%20short%20video.md):

1. `accuracy` — factual fidelity against `source_text`
2. `relevance` — core source salience vs. filler
3. `hook_effectiveness` — 1–3s scroll-stop opening
4. `payoff` — delivery on the hook's promise or question
5. `flow` — logical progression and transitions
6. `engagement` — retention, audience address, and rhythm
7. `ending_loop` — wrap-up, CTA, or loop back to the hook
8. `clarity` — single-listen readability and breath groups
9. `pacing` — 30–45s runtime fit (130–160 WPM) and point balance
10. `spoken_naturalness` — conversational read-aloud cadence
11. `visualizability` — B-roll and visual cue density

Each evaluator is defined independently and can run standalone or in any subset. The orchestrator combines three tiers:
* **Tier 1 (`core`):** Fast pure-Python deterministic heuristics (always available).
* **Tier 2 (`ml`, optional `[ml]` extra):** Local ONNX embeddings (`fastembed`) and quantized DeBERTa-v3 NLI (`onnxruntime`) with overlapping `source_text` chunking and top-k retrieval (no `torch` or `spaCy`).
* **Tier 3 (`llm`):** API-backed LLM-as-a-Judge bundled into two concurrent passes (`source_grounded` and `script_craft`).

## Installation

Install with `uv` plus the optional extras you need:

```bash
# Base install (pure-Python heuristics + CLI)
uv sync

# Optional local ONNX ML tier (embeddings + chunked NLI entailment)
uv sync --extra ml

# With one or more LLM provider SDKs
uv sync --extra openai        # OpenAI and any OpenAI-compatible server (Ollama, vLLM, OpenRouter)
uv sync --extra anthropic     # Claude
uv sync --extra google        # Gemini
uv sync --extra all-providers # All LLM providers

# Everything (all LLM providers + local ONNX ML)
uv sync --extra all
```

## CLI Usage

Pass a JSON file or pipe JSON via `stdin`:

```json
{
  "hook": "Why does your phone battery die faster after one year?",
  "points": [
    "First, look at heat when you fast-charge overnight.",
    "Instead, turn on the 80% charge limit in your phone settings.",
    "Follow for more practical tech fixes you can try tonight."
  ],
  "source_text": "A 2024 study showed lithium-ion batteries lose 12% capacity after 500 hot cycles."
}
```

```bash
# Compact normalized-score table (0.0-1.0)
uv run script-reviewer script.json

# Expand raw metrics for every criterion or one criterion
uv run script-reviewer script.json --verbose
uv run script-reviewer script.json --criterion pacing

# Machine-readable JSON output (warnings/progress go to stderr)
uv run script-reviewer script.json --format json

# Pure-Python heuristic-only run (disable both LLM and local ML)
uv run script-reviewer script.json --no-llm --no-ml

# Offline local ONNX ML run (requires [ml] extra, no LLM API calls)
uv run script-reviewer script.json --no-llm --ml

# Use an OpenAI-compatible server (Ollama, vLLM, OpenRouter)
uv run script-reviewer script.json \
  --provider openai_compatible \
  --base-url http://localhost:11434/v1 \
  --model llama3.2
```

### Exit Codes

* `0` — Evaluation succeeded (including `--no-llm`, `--no-ml`, unconfigured keys, or omitted `source_text`)
* `1` — Runtime LLM provider error (partial report with deterministic/ML metrics is still emitted)
* `2` — Invalid input, unsupported language, missing required `[ml]` extra (`--ml`), or invalid provider configuration

## Python Library Usage

```python
from script_reviewer import (
    EvaluationConfig,
    LLMConfig,
    MLConfig,
    ScriptInput,
    ScriptReviewer,
)

script = ScriptInput(
    hook="Why does your phone battery die faster after one year?",
    points=[
        "First, look at heat when you fast-charge overnight.",
        "Instead, turn on the 80% charge limit in your settings.",
    ],
    source_text="A 2024 study found heat during overnight fast charging degrades batteries.",
)

reviewer = ScriptReviewer(
    config=EvaluationConfig(target_duration_seconds=(30.0, 45.0)),
    llm_config=LLMConfig(provider="openai", model="gpt-4o-mini"),
    ml_config=MLConfig(),  # auto-used when [ml] extra is installed; pass enable_ml=False to disable
)

report = reviewer.evaluate(script)       # or: await reviewer.aevaluate(script)
print(report.overall_score)
for cid, result in report.criteria.items():
    print(cid, result.normalized_score, result.status, result.executed_tiers)
```

## Scoring & Privacy Notes

* **Normalized scores (`0.0–1.0`):** Higher is always better (`schema_version = "1.1.0"`).
* **Status & abstention:** Criteria report `complete`, `degraded` (local heuristics/ML only), or `skipped`. Without LLM judging:
  * If `[ml]` is installed and enabled, `accuracy`, `relevance`, and `payoff` score as `degraded` using local ONNX NLI entailment and embeddings (and `flow`, `hook_effectiveness`, and `ending_loop` gain local semantic/zero-shot metrics).
  * If neither `[ml]` nor LLM is active, `accuracy`, `relevance`, and `payoff` abstain (`normalized_score = None`, `status = "skipped"`) rather than fabricating proxy scores.
  * When `source_text` is omitted, `accuracy` and `relevance` skip with `no_source_text`.
* **External API privacy:** No scripts are persisted to disk, but enabling LLM judging transmits `hook`, `points`, and `source_text` to the configured LLM provider. Use `--no-llm` (optionally with `--ml`) or a local `openai_compatible` endpoint for confidential material.
