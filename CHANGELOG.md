# Changelog

## Unreleased (GLITCHMAP 2: the failure map; 2.1: the task map)

- `anatomy.gain_anatomy(holdout=True)` is the new default: each seed read is held out in turn, the other reads bin the
  item, so the split by bin is free of regression to the mean. `holdout=False` is the old estimator (same reads bin and
  measure); it inflated the flaky share (S1 66.8 → 44.9 %, D1 61 / 71 / 71 → 54 / 64 / 57 %; docs/SCREENS.md).

- `glitchmap.anatomy`: `gain_anatomy` (the net gain split by how often the seed already solves the item) and
  `reread_share` (the share of apparent fixes a re-read of the seed also produces); reproduces the second review's
  six-run numbers (61 / 71 / 71 % of the gain on seed-flaky rows; re-read share 0.35 / 0.47 / 0.58).

- `glitchmap.power`: `rule_check` simulates a decision rule under null / effect / oracle scenarios before a node pays
  for it; `certification_power` gives the referee's power at a sample size (`RefereeReport.power`).
- `fate.cold_start_tiers` (tiers from k re-reads of one program) and `fate.drift` (fresh re-reads vs saved outcomes,
  before any cross-provider comparison).
- `fate_of`: an item dead in one configuration is `dead_unconfirmed`; `defect` needs an audit label or a second
  configuration where it is dead too, `structural` one where it is alive. `LEVERS["flaky"]` now says to read more
  than once before counting a fix (a seed majority vote gains < 1 pp).
- `referee`: criterion (iv) is reported, never gated (an oracle failure detector fails it); certification needs
  >= `min_fires` fires (default 8); every firing code is reported; `false_fire` / `fail_fire` renamed
  `pass_fire_any` / `fail_fire_any`.
- README and SCREENS: corrections of the second review (the history measures item difficulty; five AdaMAST codes
  discriminate, none is certified; N3's serving drift; N2's near miss is a coin flip; $4.75).

- **`glitchmap.fate`** (round N, 2026-12-05): `tier`, `forecast` (history rate as a rank score for "will an optimizer
  fix this failure"), `fate_of` / `fate_card` (defect, structural, flaky, program-dependent, regression, with the lever
  and loss share), `flip_rates`, `regressions`. Evidence: N1 / N3 in docs/SCREENS.md.
- **`glitchmap.referee`**: certifies any failure taxonomy's codes against outcomes (lift, pass-fire, test-retest kappa,
  incremental validity over the item's history) and compares the taxonomy with the history on the fate outcome.
  Reproduces N1's numbers from its saved judge reads (`docs/round-n-data/reproduce_with_referee.py`).
- `glitchmap.stats`: `epsilon_squared`, `auc`, `cohen_kappa_binary`, `quantile`.
- Corrections from the 2026-12-05 review: the AdaMAST enricher's step-level effect where it acted is −0.22 pp
  [−1.19, +0.62], not −1.28; P1's repair rate is half re-roll (N2).
- **`glitchmap.failmap`**: `FailureMap` (record, classes, order, plan_rows, estimate) and `confirm_failures`, plain
  callables for any loop that compares candidates on items; no optimizer import.
- **`glitchmap.taskmap`** (2.1, opt-in): `TaskMap`, per-item counts kept across runs and optimizers of one task;
  `plan`, `paired_estimate` (James-Stein shrunk audit shift, metric-range clipping), `fixability` and a GEPA batch
  sampler, `ceiling`, `crossfit_leader`. From the 2026-12-04 analysis (docs/GLITCHMAP-FABLE-ANALYSIS-20261204.md).
- **GEPA adapters** `integrations.gepa_control`: `MapEvaluationPolicy` (in-run map) and `CarriedMapPolicy` (carried
  `TaskMap`). Fixed: `GEPAResult.best_idx`, and so the program `dspy.GEPA` returns, was chosen on raw means of the
  rows read; the completed vector is now written into GEPA's state (`complete_state`). New `impute_fronts`: a sparsely
  read candidate also enters the Pareto fronts of its imputed rows.
- **`FailureMap.estimate`**: `audit_shift="js"`; imputed values clipped to the metric's range (`lo`, `hi`), not [0, 1];
  an item neither read nor known for the reference raises instead of leaving the denominator; `audit_flips` is
  documented as a diagnostic (nothing acts on it). Unreachable branch of `item_class` removed.
- **MIPROv2 adapter** `integrations.mipro_control.MapMinibatchEvaluator` + `patch_mipro`: trials read planned rows and
  report the map estimate. An evaluation that raises scores 0.0, as the stock function does.
- Results, corrected after the audit: G3 (GEPA) estimates rmse 1.0-1.2 pp at 46 % of rows, but parent selection
  changed; G4u-r (MIPROv2) error 8.2 -> 2.9 pp, but a constant reaches 3.0-3.9 pp (shrinkage to the incumbent). No DEV
  difference is claimed.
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
