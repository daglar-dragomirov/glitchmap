# GLITCHMAP 2 — a failure map for any agentic optimization method (2026-12-03)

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
