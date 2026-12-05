# Chapter draft — Agreement is not validity: certifying failure taxonomies against outcomes, and what a prompt optimizer's gain is made of

Draft of 2026-12-05. Every number is quoted from a run's result block in `docs/SCREENS.md` (node and run named) or from
a script under `docs/round-r-data/`. Citations are the papers opened with `orx paper` in
`docs/LITERATURE-20261205.md`. Their venue and year still have to be checked once more before submission. Status
marks: **[M]** measured in this project; **[P]** quoted from a cited paper.

## 1. The claim

Two findings, each with a pre-registered rule and a simulated rule-power check made before any money was spent.

1. **Agreement is not validity.** AdaMAST accepts a failure taxonomy when independent LLM annotators agree on it. On
   five tasks — three question-answering, two tool-using — no code of such a taxonomy passes a simple outcome
   certification: it must fire more on failures than on passes, rarely on passes, and the same way on a re-read.
   This holds when the judge is GLM 5.3 Flash and when both the taxonomy builder and the judge are GPT-6 Luna. On
   IFBench, Sonnet 5.5 as builder and judge yields one narrow certified code (a refusal pattern, 16 % of failures,
   lift lower bound +0.05); every frequent code still fires on passing runs. The certification itself is not the obstacle: it passes codes that do track outcomes (a positive control).
2. **Much of a reflective prompt optimizer's gain is stabilization, and most of its apparent fixes are re-reads.**
   About half of a GEPA gain sits on items the seed program already solves sometimes (54–64 % on three QA tasks, 45 %
   [11, 73] pooled over eight further tasks). A plain re-read of the seed makes about three quarters of the optimized
   program's apparent fixes. For MORPHEN, a selection layer over agent forms, 77 % of the gain sits on such items.

Both findings rest on one view of an item: its **history** — how often a program solves it over repeated reads. That
view is cheap, model-agnostic and outcome-grounded.

## 2. Related work (closest first)

- **Difficulty beats trace for failure prediction** [P 2611.08285, Shi and Assunção]: on SWE-bench Verified, a
  run-independent difficulty score reaches AUROC 0.92, and trajectory-based predictors reach about 0.62. Our N1 / N3
  result (history AUC 0.84–0.98 against AdaMAST's 0.32–0.55) is the same phenomenon for induced failure taxonomies
  and for prompt optimization. We cite it as the precedent and do not claim "history beats trace" as new.
- **Adaptive taxonomies** [P 2607.16387, AdaMAST; 2503.13657, MAST]: taxonomies induced from traces and accepted by
  annotator agreement (AdaMAST) or built by hand (MAST). AdaMAST's own Terminal-Bench numbers show codes firing on
  passing trajectories. Neither certifies codes against outcomes.
- **Stochastic recovery** [P 2608.25920, "Repair or Resample?"]: reruns "repair" a share of multi-agent failures
  comparable to reflection. That paper is about multi-agent repair; ours is about the gain of a prompt optimizer.
- **Sharpening** [P 2611.02574, MOSS workshop at COLM 2026]: RLVR raises first-try accuracy without widening coverage. Our stabilization share
  is the prompt-optimization analogue.
- **Gain attribution and selection noise** [P 2610.22466, harness-delta attribution; 2610.09239, the winner's curse
  in self-improvement loops; 2611.40858; 2611.22605; 2610.12601]. S1 measures the winner's curse on our own saved
  runs (§5.3).
- **Judge and codebook validity** [P 2611.39969; 2610.35179; 2609.33044]: agreement is not validity for judges and
  codebooks; verdicts vary even under pinned settings. The referee turns this into a per-code test.

## 3. Instruments (library `glitchmap`, 101 tests)

- **Referee** (`glitchmap.referee`). For each code it reports:
  - (i) lift: the rate on failures minus the rate on passes, with its bootstrap lower bound > 0;
  - (ii) pass-fire ≤ 5 %;
  - (iii) test–retest κ over two judge reads, with lower bound ≥ 0.6;
  - and at least 8 fires.
  
  Incremental validity over history is reported, never gated: a perfect failure detector fails it (§0.3 of the
  review).
- **Rule power** (`glitchmap.power`). Before a node pays, its decision rule is simulated under null / A-A, the hoped-for
  effect, and an oracle. Two earlier rules in this project failed this check after they had cost money.
- **Anatomy** (`glitchmap.anatomy`). Two measures:
  - the gain mean(best) − mean(seed), split by the seed's per-item pass rate (never / flaky / always);
  - the re-read share: of the seed failures an optimized program solves, the share another read of the seed solves
    too.
- **Fate and drift** (`glitchmap.fate`). Fate gives each item a tier from its history (dead / hard / easy, plus
  `dead_unconfirmed`). Drift is the shift of fresh re-reads against saved reads; run it before any cross-provider
  comparison.

## 4. Agreement is not validity

### 4.1 Setup

Traces:
- N1: 200 base-program rollouts per task on HotpotQA, HoVer and IFBench.
- N3: 150 / 147 rollouts on ToolHop and BFCL multi-turn.

All rollouts use GLM 5.3 Flash. Each task's AdaMAST taxonomy was induced by the stock generator and accepted by its
stock agreement gate (κ 0.95–1.00 on the tool tasks).

### 4.2 The judge as it ships (N1, N3) [M]

AdaMAST's codes fire on 26–88 % of passing rollouts on the QA tasks, and on 86–99 % on the tool tasks. No code passes
certification on any task. Item history predicts which failures an optimizer later fixes far better:
- N1, ε² of the fate class: 0.72 / 0.33 / 0.32, against 0.02 / 0.05 / 0.02 for AdaMAST's first code.
- N3, AUC: 0.84 [0.73, 0.93] against 0.49.

### 4.3 Positive control (R2, run e38c8015) [M]

The same referee was run on the same 600 traces with three code sources.

| task | deterministic signatures | AdaMAST, score-aware GLM judge | MAST, score-aware GLM judge |
|---|---|---|---|
| HotpotQA | 7 codes certified | none | none |
| HoVer | 6 codes certified | none | none |
| IFBench | 6 codes certified | **A.8, A.9** certified | **FM-1.1, FM-3.3** certified |

- **Deterministic signatures** (G5 / G5r): certified on all three tasks. These are in-sample and have κ = 1 by
  construction, so they are the weak half of the control.
- **Score-aware judges** (the stock AdaMAST judge, or MAST's 14 modes, with the metric's verdict appended to the
  trace): certified on IFBench. A.9 fires on 34 failures and 0 passes, lift +0.79, κ 0.85.

Verdict CALIBRATED (3 of 3). The referee says yes to LLM-judged codes that track outcomes.

### 4.4 A stronger judge (R1, run edabb540) [M]

Arms, all score-blind:
- A0: GLM taxonomy, GLM judge (N1 / N3, saved).
- A1: GLM taxonomy, GPT-6 Luna judge.
- A2: Luna-built AdaMAST taxonomy, Luna judge.

No code was certified on any task in any arm. Pooled pass-fire by arm:

| arm | pooled pass-fire |
|---|---|
| A0 | 61.8 % |
| A1 | 60.7 % |
| A2 | 43.8 % [lower bound 39.9] |

Luna lowers firing on passing runs (BFCL 86 → 30 %, ToolHop 99 → 51 %). Still, every frequent code fails pass-fire
or test–retest, and the any-code AUC stays below 0.70 on 4 of 5 tasks. Verdict **JUDGE-INDEPENDENT**.

Rule power (simulated, `docs/round-r-data/r1_rule_power.py`):
- a good judge is labelled DEPENDENT 100 % of the time;
- agreement without validity is labelled INDEPENDENT 98 % of the time.

### 4.5 A frontier-family judge (R6 / R6b, runs 29af36f6 and 0efef2bd) [M]

IFBench only, the task most favourable to an LLM judge (R2's positive control certified codes there). Sonnet 5.5
built its own AdaMAST taxonomy on the same 200 traces (28 codes; it did not pass AdaMAST's agreement gate, Fleiss κ
0.52 against 0.75, and was used as returned) and judged them score-blind, two reads (R6b completed the second read,
which R6's budget cap had cut at 98 traces).
- Codes fire on **33.5 %** of passing runs (lower bound 25.8 %); the frequent codes fail pass-fire (C.7 21.9 %,
  B.1 16.1 %).
- One code is certified: C.5, a refusal that drops the task's other format obligations — 7 failures / 1 pass, κ 1.00,
  lift +0.16 with lower bound +0.05, below the pre-registered 0.10 floor for a judge-dependence verdict.

Verdict **MIXED**. The rule's simulation labels a Luna-like judge MIXED 24.5 % of the time and a borderline good judge
44 %, so the verdict means "partly": a frontier-family judge finds one narrow outcome-tracking code, and nothing
frequent.

### 4.6 Reading

Read together, R2 and R1 separate the two explanations. With the outcome in view, a weak judge produces certifiable
codes. Without it, a stronger judge applying an agreement-accepted taxonomy does not. The deficit lies in what the
taxonomy is accepted on, not in judge strength. A practical consequence follows: certify a taxonomy's codes against
outcomes before using them as feedback, and report the referee table beside the agreement κ.

## 5. What a prompt optimizer's gain is made of

### 5.1 First observation (D1, HotpotQA / HoVer / IFBench) [P, Fable review]

Six-run panels gave:
- a flaky share of 54 / 64 / 57 % (the part of the gain on items the seed solves only sometimes; 61 / 71 / 71 % as first
  reported, with the regression to the mean described in §5.2);
- re-read shares of 0.35 / 0.47 / 0.58.

### 5.2 Generality (S1, run 9914786f) [M]

Two saved GLM GEPA runs per task on nine RIDER tasks. The seed and each run's best program were re-read fresh on
every selection row: seed × 6, each best × 2.

Pooled over the eight aligned tasks (490 rows):

| measure | value [95 % CI] |
|---|---|
| net gain | +4.3 pp [+2.3, +6.5]; 7 of 8 tasks positive |
| flaky share, held out | **44.9 % [11, 73]** (66.8 % [41.1, 98.6] as first reported) |
| re-read share | **72.9 % [64.8, 81.7]** |

**Correction.** The node's estimator binned each row by the seed's six reads and measured the seed's mean with the
same reads, so rows binned "never" gained and rows binned "always" lost by regression to the mean alone. With each seed
read held out in turn (the other five bin the row), the flaky share is 44.9 % and never-solved rows carry +2.75 of the
+4.30 pp, mostly on ToolHop and BIRD (`docs/round-r-data/s1_split_half.py`; A/A check in `tests/test_anatomy.py`).
The node answered GENERAL under its own estimator; the same rule on the held-out estimator gives MIXED. The net gain
and the re-read share do not bin on the seed's reads and are unchanged. ToolHop is the clearest exception: its gain sits
on rows the seed never solves (re-read share 0.24).

Rule power (`docs/round-r-data/s1_rule_power.py`):
- an A/A panel is labelled GENERAL 1.7 % of the time;
- gain on never-solved rows only, 0 %;
- D1's effect size, 100 %.

### 5.3 The winner's curse on our own runs [M]

The saved PARETO means of the selected best programs shrink on fresh reads of the same rows:
- AIME: 0.67 / 0.82 → 0.53;
- LiveBench: 0.79 / 0.86 → 0.68;
- NatPlan: 0.94 / 0.92 → 0.88;
- LCB: the selected program is below its seed.

This is the effect of 2610.09239, measured without a new run.

### 5.4 The same anatomy for a selection layer (D3.2, $0) [M]

MORPHEN's 1.0 item rule has no fitted parameter. On the 1,421 selection rows of its seed-0 GEPA / MIPROv2 / SIMBA
cells (the eight S1 tasks):
- it gains **+11.5 pp [+9.6, +13.6]** over the program;
- **77 % [69, 85]** of that gain sits on seed-flaky rows.

Of the 200 items it rescues, 75 % are seed-flaky and 16 % are seed-never.

### 5.5 Reading

A vote over agent forms mostly turns "sometimes" into "reliably". A reflective optimizer does so for about half of
its gain; the rest sits on items the seed never solves, concentrated on two of eight tasks. Any claim of new capability has to clear the re-read floor, and an optimizer's
comparison table should carry a dollar-matched self-consistency control.

## 6. Limits

- **One seed per node.** GLM 5.3 Flash is the task model everywhere; one provider (wafer/us) is used throughout a round.
  The saved runs used other providers, so drift is measured (BFCL −12 pp, ToolHop +26 pp) and both arms are always
  read fresh.
- **Judges.** GLM and GPT-6 Luna on five tasks; Sonnet 5.5 on IFBench only, with its taxonomy `review_required`
  and its second read taken in two sessions (R6, R6b). Opus- or Fable-class judges are untested. HotpotQA's Luna
  taxonomy was also `review_required` and used as returned.
- **In-sample rows.** S1's best programs were selected on the rows it re-reads. The anatomy describes where their gain
  sits, not its out-of-sample size.
- **MORPHEN forms.** D3.2 uses MORPHEN's 1.0 / 1.1 forms on selection rows, not the 1.2 forms on fresh items.
- **PUPA.** PUPA dropped out of S1 for an infrastructure reason: its untrusted model and judge were not wired, so every
  read scored 0. A repair node costs about $0.3.

## 7. What would change the claims

- **A stronger judge on more tasks.** R6 / R6b gave MIXED for Sonnet 5.5 on IFBench (one narrow code). If an Opus- or
  Fable-class judge certifies codes with a clear lift (lower bound ≥ 0.10) on ≥ 2 of 5 tasks, §4 becomes "agreement is
  not validity for judges below that class".
- **S1 on fresh items.** If a pre-registered fresh-item version of S1 (held-out bins) puts the flaky share's upper
  bound below 40 %, §5 shrinks to the in-sample statement.

## 8. Cost of the evidence in this chapter

| round | nodes | cost |
|---|---|---|
| Round N | N1, N2, N3 | $4.75 |
| Round R | R2, R1, S1, smokes | $9.05 (cap $12) |
| R6 (frontier-family judge, IFBench) | R6, R6b | $18.05 ($15.14 + $2.91) |
| D3.2 and the rule-power checks | — | $0 |
