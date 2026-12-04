# GLITCHMAP 2 — a failure map for any agentic optimization method (2026-12-03)

> **Status 2026-12-04.** An audit of G3 and G4u ([GLITCHMAP-FABLE-ANALYSIS-20261204.md](GLITCHMAP-FABLE-ANALYSIS-20261204.md))
> found both results overstated. G3: the estimates were accurate, but the warm candidates owned the Pareto fronts and
> parent selection changed, so it was not "the same search at 46 % of the rows". G4u-r: a constant predictor nearly
> matches the map objective, so the gain is shrinkage to the incumbent, not the map. The in-run estimator as shipped
> is worse than a random subset across 67 runs until an audit shift is added. What survives and is stronger: item
> classes are a property of the task, so the map is now carried across runs (`glitchmap.taskmap`, section "2.1"
> below). `FailureMap.estimate` reports `audit_flips` as a diagnostic only; no full read is triggered by it.

**Scope, set by the user (2026-12-03): GLITCHMAP is a universal tool for agentic systems and the methods that improve
them, not an improvement of GEPA.** GEPA is one testbed, chosen because the stand exists.
`RETHINK-FABLE-20261203.md` framed its redesign as GEPA plug-ins. Its measurements still hold. Its framing is replaced
by this note.

## What stays from 1.x and the rethink

- **Diagnosis as text for the proposer is dead.** We fed failure labels to the LLM that rewrites prompts, on 228
  mutations (PS0–PS5) and in whole runs. It made no difference, and AdaMAST's version was negative.
- **What a loop already knows about where its program fails is the usable asset.** Every candidate is read on
  every item, and some failures reproduce while others are re-rolls. This knowledge exists in **every** method of
  the loop below. Using it does not ask any LLM to do anything.

```
look at failures  ->  propose a candidate  ->  evaluate candidates on items  ->  accept / select
 (GEPA, TextGrad, ProTeGi, AdaMAST,          (GEPA, MIPROv2, OPRO, AFlow, ADAS,
  RIDER-4D, a human)                           RIDER-4D, any prompt/agent search)
```

## The universal services (`src/glitchmap/failmap.py`, plain callables, no optimizer import)

| service | question it answers | who can use it |
|---|---|---|
| `confirm_failures(scores, rerun)` | is the failure a proposer is about to learn from stable, or a re-roll? | every failure-driven proposer |
| `FailureMap.record / classes / order` | which items are dead, contested or unanimous across the candidates seen so far? | every method that evaluates more than one candidate |
| `FailureMap.plan_rows / estimate` | which items must a new candidate be read on, and what is its full score? | every method that compares candidates on a dev set |
| certified taxonomy (1.x: `certify`, `induce`, `judge`) | what fails and where, for the developer | report layer, off the optimization path |

Adapters (GEPA `EvaluationPolicy` / `AcceptanceCriterion`, a DSPy optimizer wrapper, the Claude Code host) are
thin and live in `integrations/`.

## Evidence plan, in small orx iterations (`docs/SCREENS.md` keeps the results)

1. **G2: stable-failure gate.** Mutation level, GEPA's proposer as the instance. Do proposals written from
   reproducible failures carry more real gain, and does confirmation halve the null gate rate?
2. **G3: map-planned evaluation in a closed loop.** A method reads new candidates on the planned rows only, and is
   held against itself at full reading.
3. **Universality.** The same services on a second method, a non-GEPA proposer or optimizer, and on an agentic system
   with tools (a ReAct agent), not only on a fixed DSPy pipeline.

Each step is decided by a rule written before its run. GLM 5.3 Flash (wafer/us) for every role, one seed.

## 2.1 — the task map, carried across runs (2026-12-04)

`glitchmap.taskmap.TaskMap` keeps per-item counts for every run and optimizer on one task. Three consumers:
the evaluator (`plan` + `paired_estimate`, GEPA: `CarriedMapPolicy`), the proposer (`fixability`,
`make_fixability_sampler`: no reflection minibatch made only of dead rows) and the reporter (`ceiling`,
`crossfit_leader`). Tests, each a small orx node with a rule fixed before its run (docs/SCREENS.md):

- **P1**, randomized repair test: is a parent's failure on a hard row repaired at least twice as often as on a dead row?
- **P2**, GEPA second run with the carried map on HotpotQA and HoVer: cheaper, accurate, search not distorted, DEV not
  worse.

Results (docs/SCREENS.md): **P1 SUPPORTED** (dead rows repaired 6.6 / 3.2 %, hard rows 36 / 27 %, ratio intervals
[3.7, 8.8] and [5.6, 14.6]); the proposer consumer stays. **P2 STOP EVALUATOR CONSUMER** (throughput x1.88 / x1.49
against x1.6, rmse 0.67 / 1.66 pp, DEV lower bounds -3.33 / -8.0 pp against -3); `CarriedMapPolicy` is kept only as an
experiment.
