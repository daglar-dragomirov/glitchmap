# Changelog

## Unreleased (GLITCHMAP 2: the failure map)

- **`glitchmap.failmap`**: `FailureMap` (record, classes, order, plan_rows, estimate) and `confirm_failures`, plain
  callables for any loop that compares candidates on items; no optimizer import.
- **GEPA adapter** `integrations.gepa_control.MapEvaluationPolicy`: a new candidate is read only on the planned rows
  (top 40 % by disagreement + 10 % audit), the rest imputed. G3: 46 % of rows read, estimate rmse 1.0-1.2 pp; at half
  the budget DEV equal to GEPA at the full budget (74.3 = 74.3).
- **MIPROv2 adapter** `integrations.mipro_control.MapMinibatchEvaluator` + `patch_mipro`: trials read planned rows and
  report the map estimate. G4u-r: the error of the score MIPROv2 selects on falls from 8.2 to 2.9 pp at the same rows
  (ADOPT). An evaluation that raises scores 0.0, as the stock function does.
- Diagnoses as text for the proposer (1.x) are kept as a developer report; screens PS0-PS5, G2, G5, G5r and G6 found
  no gain from them inside an optimizer.

## 1.1.0 — 2026-12-01

- **Online mode completed inside GEPA.** `GlitchmapEnricher(certify_every=N, certify_window=W)`: after N new minibatch
  runs, pending candidate modes (found online from uncovered failures) are certified on the last W runs with the same
  kappa / lift / support gates, so a mode learned during optimization can drive mutations. Before, online candidates
  were never certified inside an optimizer loop. `Glitchmap.recertify(traces)` does the step; a certified mode that is
  merely absent from the window keeps its status (absence is not evidence against it); one with negative lift still
  retires.
- Experiments: GPT-6 Luna as the diagnostic model (reflection, judges, taxonomy building) with GLM 5.3 Flash as the
  task model; arms GEPA, + AdaMAST, + GLITCHMAP (frozen), + GLITCHMAP (online).

## 1.0.0 — 2026-11-29

First stable release. Not published to PyPI; install from the repository.

### Library
- Public API in `glitchmap/__init__.py`; errors derive from `GlitchmapError` (`ConfigError`, `LLMError`,
  `BudgetExceeded`, `TaxonomyError`).
- `ModelConfig` / `GLM_OPEN_INFERENCE` / `default_llm()`: one place for model settings; default GLM 5.3 Flash on
  OpenRouter, pinned to open-inference, reasoning effort low; `GLITCHMAP_*` environment overrides.
- `Glitchmap(llm=None)` uses the default model.
- Deterministic signals are certified like every other mode (they need a positive lift); triage trusts only
  certified signals.
- Planner: the target is chosen by expected gain; it is injected only if its fix posterior beats the plain-reflection
  arm (Thompson sampling, `prior_fix`).
- `Config.judge_only_certified`: no judge calls in an optimizer loop when nothing is certified.
- `Judge.prompt()` / `Judge.postprocess()` split, so any backend (a subagent, a person) can answer a judge prompt.
- GEPA: `segment_dspy_batch` (DSPy trajectories → per-component calls), child-outcome callback.
- Contrast falls back to the evaluator's feedback when no correct output exists.

### Claude Code plugin (`plugins/glitchmap`, marketplace in `.claude-plugin/`)
- Hooks for SessionStart, UserPromptSubmit, PostToolUse, PostToolUseFailure, Stop, SubagentStop, SessionEnd;
  non-blocking by default (opt-in `gate: "strict"`); never installs anything.
- Episodes per user turn; outcome labels from tests (fail → pass), user corrections and acknowledgements.
- Jobs answered by the `glitchmap-diagnoser` subagent (no API key) or an OpenRouter model (`backend: "provider"`);
  every receipt validated and every quote verified before it changes the store.
- Live certification (the offline test), randomized reminder holdout, `glitchmap live report`.

### Tooling
- ruff, pyright (standard), pytest with coverage ≥ 85 %, GitHub Actions on Linux and Windows.
- `experiments/xm/`: the GEPA vs AdaMAST vs GLITCHMAP stand (budget proxy, runner, analysis).

## 0.1.0 — 2026-11-29

Initial version: contrastive induction, per-mode certification, online updates, expected-gain planner, causal check,
GEPA enricher, DSPy feedback metric, offline CLI, smoke test.
