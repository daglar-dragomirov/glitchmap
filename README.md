<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/lockup-dark.png">
    <img src="assets/lockup-light.png" alt="GLITCHMAP" width="600">
  </picture>
</p>

<p align="center">
The outcome-grounded layer under failure taxonomies. GLITCHMAP keeps a map of where LLM programs fail, item by item,
across runs and re-reads. From it, it separates noise from real fixes, measures how hard each failure is, routes it
to a lever, and certifies any failure taxonomy, AdaMAST's included, against outcomes instead of annotator agreement
</p>

<p align="center">
  <a href="#results"><b>Results</b></a> &nbsp;|&nbsp;
  <a href="docs/SCREENS.md"><b>Every experiment</b></a> &nbsp;|&nbsp;
  <a href="docs/ANALYSIS.md"><b>Analysis vs AdaMAST</b></a> &nbsp;|&nbsp;
  <a href="#claude-code-plugin"><b>Plugin</b></a> &nbsp;|&nbsp;
  <a href="docs/RIDER-INTEGRATION.md"><b>RIDER-4D integration</b></a> &nbsp;|&nbsp;
  <a href="CHANGELOG.md"><b>Changelog</b></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-1.1.0-A0000C?labelColor=0A0A0B" alt="version 1.1.0">
  <img src="https://img.shields.io/badge/python-3.13-A0000C?labelColor=0A0A0B&logo=python&logoColor=white" alt="Python 3.13">
  <img src="https://img.shields.io/badge/tests-101%20passed-A0000C?labelColor=0A0A0B" alt="tests">
  <img src="https://img.shields.io/badge/license-MIT-A0000C?labelColor=0A0A0B" alt="License MIT">
</p>

---

## Results

### Agreement is not validity; most of an optimizer's apparent fixes are re-reads (round R, 2026-12-05)

Three nodes, rules and simulated rule power fixed before each run, $9.05 in all ([docs/SCREENS.md](docs/SCREENS.md),
round R; chapter draft: [docs/CHAPTER-DRAFT-20261205.md](docs/CHAPTER-DRAFT-20261205.md)).

| node | question | verdict | headline |
|---|---|---|---|
| R2 | can the referee say yes at all? | **CALIBRATED** (3 of 3 tasks) | a score-aware judge's AdaMAST codes A.8 / A.9 and MAST's FM-1.1 / FM-3.3 are certified on IFBench |
| R1 | is round N's null about the GLM judge? | **JUDGE-INDEPENDENT** | with GPT-6 Luna as judge and taxonomy builder, still no code certified on 5 tasks; codes fire on 44 % of passing runs (GLM: 62 %) |
| R6 / R6b | and with a frontier-family judge? | **MIXED** (IFBench) | Sonnet 5.5 as taxonomy builder and judge: codes fire on 34 % of passing runs; one narrow code is certified (C.5, a refusal pattern: 7 failures / 1 pass, κ 1.0), with a lift lower bound of +0.05, below the 0.10 floor for "judge-dependent" |
| S1 | is "the gain is stabilization" general? | **GENERAL** as run; **MIXED** after the correction (8 RIDER tasks) | a re-read of the seed makes 73 % [65, 82] of the apparent fixes; 45 % [11, 73] of GEPA's gain sits on rows the seed solves sometimes (67 % as first reported, inflated by regression to the mean; see the correction in docs/SCREENS.md) |

- The referee certifies codes that track outcomes. It certifies none of an agreement-accepted, score-blind taxonomy,
  whether GLM or Luna judges; on IFBench a Sonnet 5.5 judge finds one narrow code and nothing frequent. The gap is
  mostly in what the taxonomy is accepted on, not in the judge's strength.
- Saved in-sample bests shrink on fresh reads (AIME 0.67 / 0.82 → 0.53): the winner's curse, on our own runs.
- MORPHEN's selection layer is the same kind of gain: 77 % [69, 85] of its +11.5 pp sits on seed-flaky rows
  (`docs/round-r-data/d32_morphen_anatomy.py`, $0).
- Limits: one seed; the frontier-family judge (Sonnet 5.5) was tested on one task; S1's best programs were selected on the rows re-read; PUPA dropped
  out for an infrastructure reason.

### Fate, and a referee for failure taxonomies (round N, 2026-12-05)

A failure taxonomy names what went wrong in one trace. GLITCHMAP measures two things a trace cannot show: how hard
the item is, from its **history** across runs (`glitchmap.fate`), and whether a taxonomy's codes track outcomes at all
(`glitchmap.referee`). Three nodes, rules fixed before each run, GLM 5.3 Flash for every role, $4.75 in all
([docs/SCREENS.md](docs/SCREENS.md), round N; design: [the review](docs/GLITCHMAP-VERDICT-FABLE-20261205.md);
re-derivation and limits: [the second review](docs/GLITCHMAP-NEXT-FABLE-20261205.md)).

| | HotpotQA | HoVer | IFBench | ToolHop | BFCL multi-turn |
|---|---|---|---|---|---|
| ranks "the optimized program will solve this failure": history (ε² / AUC) | 0.72 / 0.98 | 0.33 / 0.87 | 0.32 / 0.85 | AUC 0.80 | AUC 0.97 |
| the same from AdaMAST's codes | 0.02 / 0.46 | 0.05 / 0.44 | 0.02 / 0.49 | AUC 0.55 | AUC 0.32 |
| AdaMAST codes fire on **passing** rollouts | 37 % | 88 % | 26 % | 99 % | 86 % |
| codes that discriminate (lift > 0) / also specific and stable (certified) | 1 / 0 of 10 | 2 / 0 of 17 | 2 / 0 of 20 | — | — |

ε² is the share of the outcome's variance the partition explains. AUC is 0.5 for a coin and 1.0 for a perfect ranker.

What this does and does not show:

- **The history measures item difficulty.** It predicts a plain re-read of the unoptimized program about as well as
  the optimized one (AUC 0.86 / 0.85 vs 0.87 / 0.85 on HoVer / IFBench). What is specific to the optimizer is the
  level: it solves +18 to +58 pp more of the non-dead failures than a re-read, and +1 to +4 pp of the dead ones.
  Five re-reads of the seed alone give AUC 0.74–0.77, so a cold start works too (`cold_start_tiers`).
- **AdaMAST's codes, with a GLM builder and judge, carry little about outcome.** Five codes do fire more on failures
  than on passes. None is also specific (≤ 5 % of passes) and stable on a re-read. Read the codes as describing
  behaviour: a program can answer from memory and still be right.
- **N1, GLITCHMAP WINS** by its rule: 200 rollouts per task, the GEPA team's stock AdaMAST judge, read twice. The
  history tier beats AdaMAST's partition on all three tasks, lower bounds +0.57 / +0.15 / +0.12. The ε² part of that
  rule would be lost by a perfect failure detector too (it scores 0.07–0.14), so the informative numbers are the
  pass-fire, the lift and the re-read κ.
- **N3, HOLDS** by its rule: pooled AUC 0.84 [0.73, 0.93] vs AdaMAST 0.49, difference +0.36 [+0.19, +0.52], 46
  items. The judged traces came from another serving set-up than the saved runs (ToolHop seed 57 % fresh vs 32 %
  saved). On matched rows 0.90 vs 0.46; without the dead tier 0.66 [0.45, 0.84]; BFCL is 10 rows.
- **N2.** A plain re-read of the same program flips 13–18 % of failed hard items. GEPA's proposal repairs 13–16 pp
  more of them, measured on the rows its instruction was written from.

Limits: one seed; GLM as taxonomy builder and judge, not the frontier models of AdaMAST's paper (round R's R1 then tested GPT-6 Luna); the tool-using comparison rests on 46 items; "dead" is a property of item, model and serving set-up,
so `fate_of` calls a row dead in one configuration only `dead_unconfirmed`.

### The failure map: what holds after an independent audit (2026-12-04)

An optimizer compares candidate programs on a dev set. Reading every candidate on every item is expensive, so it reads
a sample, and then promotes the candidate whose sample happened to score high: the winner's curse. GLITCHMAP's
`FailureMap` records how every candidate scored on every item it was read on, tells the optimizer which items a new
candidate must be read on (where earlier candidates disagree, plus a random audit), and imputes the rest. It was put,
unchanged, into GEPA (G3) and MIPROv2 (G4u, G4u-r). An independent re-analysis of every log
([docs/GLITCHMAP-FABLE-ANALYSIS-20261204.md](docs/GLITCHMAP-FABLE-ANALYSIS-20261204.md)) changed how both results read.

**MIPROv2** (dspy 3.4.1, `auto="medium"`, minibatches of 35; GLM 5.3 Flash on OpenRouter `wafer/us`; one seed). Error
of the score MIPROv2 selects on against the full score, pooled over 47 full evaluations:

| objective | error (MAE) | bias |
|---|---|---|
| stock random minibatch | 8.2 pp | +8.2 |
| failure map | 2.9 pp | +0.2 |
| **a constant: the current best full score, no rows read** | **3.0-3.9 pp** | — |

The stock objective carries the winner's curse in pure form. But a constant does almost as well as the map, so the
gain is shrinkage to the incumbent, not the map's choice of rows. The fixed rule (MAE ≤ 0.75 × stock) was passed, and
is also passed by the constant: the verdict ADOPT stands as written, and does not show what it was meant to show.
DEV300 of the returned programs (+2.0 and +1.3 pp) is inside one-seed noise.

**GEPA** (map arm at half of the anchor budget; same model and provider; one seed). The estimates were accurate (rmse
1.0 pp on HotpotQA over 10 completed candidates, 1.2 pp on HoVer over 9) at 46 % of the rows. But the search was not
the same search: the three candidates read in full at the start owned the per-row Pareto fronts and were chosen as
parents in 50-54 % of iterations, against 9-17 % in plain GEPA. The fixed rule's verdict was "mechanism failed"
(HotpotQA throughput 1.685 against 1.7; warm-up arithmetic, not a substantive miss). DEV300 74.3 = 74.3 (map at half
budget vs plain at full budget) is inside one-seed noise and is not claimed.

**Across 67 saved runs on 12 benchmarks**, the library's estimator as shipped in 2.0 (unread rows equal to the
parent) erred by 4.3 pp at 46 % of rows, worse than the plain mean of a random subset of the same size (2.8 pp). With
a James-Stein-shrunk audit shift (now `estimate(..., audit_shift="js")`) it errs by 1.9-2.2 pp, 20-35 % better than
random.

**What the audit found instead: an item's difficulty belongs to the task, not to the run.** The per-row solve rate
correlates 0.91-0.95 between independent runs. Rows no GEPA candidate solved are not solved by MIPROv2, SIMBA or
MORPHEN's forms either (HotpotQA: 0 of 26). A map carried from earlier runs estimates a new run's candidates better
than one built inside the run (1.30 vs 1.63 pp) and needs no warm-up. In saved GEPA traces a failure on a "dead"
training row is repaired 5 % of the time, on a hard row 29 % (observational). This is GLITCHMAP 2.1's
`glitchmap.taskmap`. Two tests with rules fixed before the runs (2026-12-04): **P1**, randomized: with the parent
held fixed, GEPA's proposer repairs a dead training row 6.6 % / 3.2 % of the time and a hard row 36 % / 27 %
(HotpotQA / HoVer), so dead rows are kept out of reflection minibatches (`make_fixability_sampler`). N2
(2026-12-05) added the null P1 lacked: a plain re-read of the same parent alone flips 17.6 % / 13.0 % of the failed
hard rows, so the proposer's own share is +15.6 / +13.4 pp. Half of the raw rate is re-roll; the rest is real
repair. **P2**, a whole
GEPA run whose evaluator reads only what the carried map calls open: estimates accurate (rmse 0.7 / 1.7 pp) and
throughput x1.88 on HotpotQA, but only x1.49 on HoVer (rule: x1.6), and the DEV check failed on both. The carried-map
evaluator (`CarriedMapPolicy`) is therefore not recommended; it stays in the library as an experiment.

Limits: one seed, two tasks (HotpotQA, HoVer) for the closed-loop runs, GLM only. Cost: $7.23 (GEPA) and $11.82
(MIPROv2). Evidence and fixed rules: [docs/SCREENS.md](docs/SCREENS.md) (G3, G4u, G4u-r, audit, P1, P2). P1 + P2: $16.02.

### What did not work: failure diagnoses as text for the optimizer

GLITCHMAP 1.x, and AdaMAST, hand named failure modes to the LLM that rewrites the prompt. Measured at the level of
single GEPA mutations (228 paired mutations, a second plain sample as the null): GLITCHMAP +0.65 pp [−0.25, +1.53]
where it acted; the GEPA team's AdaMAST enricher −0.22 pp [−1.19, +0.62] where it acted (n 90). The pooled
−1.28 pp reported earlier came from mutations where it injected nothing (corrected by the 2026-12-05 review). Three follow-ups, each with a rule fixed in
advance, were rejected: a stable-failure gate (G2), executable failure signatures (G5, G5r) and "do executable modes
predict what an optimizer can fix" (G6). Whole runs (below) show no measurable effect either way. The taxonomy stays
in the package as a report for the developer, off the optimization path.

### Earlier: GLITCHMAP 1.x inside GEPA's reflection, whole runs

**GEPA vs GEPA + AdaMAST vs GEPA + GLITCHMAP** on the three benchmarks of the GEPA team's AdaMAST post (HotpotQA,
IFBench, HoVer), every role on GLM 5.3 Flash (OpenRouter, open-inference), one seed, equal metric-call budgets,
300 DEV items per benchmark (2026-11-30).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/chart-xm-dark.png">
    <img src="assets/chart-xm-light.png" alt="GEPA, + AdaMAST, + GLITCHMAP on HotpotQA, IFBench, HoVer" width="820">
  </picture>
</p>

| DEV300 accuracy, % | unoptimized | GEPA | **+ AdaMAST** | **+ GLITCHMAP** |
|---|---|---|---|---|
| HotpotQA (exact match) | 57.7 | 77.0 | 77.7 | 77.3 |
| IFBench (constraint score) | 84.9 | 89.3 | 88.7 | 90.2 |
| HoVer (all supporting docs) | 54.0 | 69.0 | 68.7 | 69.7 |

| paired difference, pp [95 % CI] | + AdaMAST − GEPA | + GLITCHMAP − GEPA | GLITCHMAP − AdaMAST |
|---|---|---|---|
| HotpotQA | +0.7 [−2.7, +3.7] | +0.3 [−3.0, +3.7] | −0.3 [−3.3, +2.7] |
| IFBench | −0.6 [−3.4, +2.3] | +0.9 [−1.9, +3.7] | +1.5 [−1.2, +4.2] |
| HoVer | −0.3 [−4.3, +3.7] | +0.7 [−4.0, +5.3] | +1.0 [−3.7, +5.3] |
| **all 900 items** | **−0.1 [−2.1, +1.9]** | **+0.6 [−1.5, +2.8]** | **+0.7 [−1.3, +2.8]** |

| cost and behaviour (billed, GLM via open-inference) | + AdaMAST | + GLITCHMAP |
|---|---|---|
| total for the three optimizations + DEV | $8.45 | $7.28 |
| of which the failure judge | $0.22 | **$0.03** (7× less) |
| one-time taxonomy (3 benchmarks) | $0.38 | $0.62 |
| reflective mutations that received diagnosis | HotpotQA 26, IFBench 21, HoVer 134 examples | 5 / 47, 2 / 35, 0 / 47 (HoVer: nothing certified) |
| taxonomy as accepted | 24 / 30 / 24 codes, "accepted", macro κ 1.00 / 0.91 / 0.89 on 15–22 errors | certified: 2 of 9 / 1 of 6 (+ the refusal signal) / 0 of 5 induced modes (per-mode κ and lift lower bounds) |

**Read it as: no measurable effect, either way.** At this budget on GLM, neither the GEPA team's AdaMAST enricher nor
GLITCHMAP moves GEPA's DEV accuracy beyond what one seed can resolve: every interval contains zero, the pooled
intervals are about ±2 pp wide. The HoVer GLITCHMAP arm is, by construction, plain GEPA re-run on another
provider (nothing passed certification, so nothing was injected) and lands +0.7 pp from the anchor — that is the noise
level of a single run. What GLITCHMAP does measurably: it declines to act when its modes are not reliable
(AdaMAST accepted every taxonomy with κ ≥ 0.89 on ≤ 22 errors; GLITCHMAP certified 3 of its 20 induced modes, plus one deterministic signal, on 120 held-out runs per benchmark), and
its judge costs 7× less because it only reads failures and only when something certified can fire.

Conditions, kept identical to RIDER-4D's official GEPA anchors (R162 HotpotQA, R168 HoVer, R166 IFBench): train = FIT,
GEPA valset = PARETO (300), budgets 6871 / 7051 / 3593 metric calls, reflection minibatch 3, Pareto selection, no
merge, seed 0. Caveats:

- **GEPA is not re-optimized.** Its column is the anchors' saved best programs, re-evaluated on the same DEV300
  through open-inference ($0.52). The anchors were optimized on GMICloud; re-evaluation moved them by −1.0, +0.3,
  −0.6 pp (HotpotQA, HoVer, IFBench), so provider drift is within the noise, but the two new arms were optimized on
  open-inference and the anchors were not.
- **One seed**, by decision; the GEPA team's post used three. Differences under ~3 pp per benchmark cannot be resolved.
- **The AdaMAST arm is the official pieces with minimal glue**: gepa main's `reflective_dataset_enricher` hook
  (commit 3d081d54, not in a gepa release), the GEPA team's judge and enricher (`failure_taxonomy`, companion repo
  @cece368), stock `adamast` 0.2.2.2 taxonomies. Ours: turning DSPy trajectories into per-component calls (the same
  for both arms), and handing their judge the reply text (dspy returns `{text, reasoning}` for reasoning models; the
  first attempt passed the dict and was restarted). Every role, including AdaMAST's internal calls, ran on GLM 5.3
  Flash: every client was configured with it explicitly, and all 172 k calls went through a budget proxy that pinned
  the provider (open-inference) and, from the start of the two compared arms, also forced the model (0 other-model
  requests logged). The post's
  gains (+2.3 / +8.6 / +9.7 pp) were with Claude Haiku 4.5 as task model and Sonnet 4.6 as reflection and judge.
- Both taxonomies were built from the same 200 base-program traces (PARETO[100:300], inside the valset, as in the
  post). TEST was never opened.

Evidence: [`results/xm-20261130/`](results/xm-20261130/) (`report.json`, every run's per-item DEV results,
instructions and code version, both arms' taxonomies, the traces they were built from, per-tag cost summary).
Stand: [`experiments/xm/`](experiments/xm/); each arm ran from its own branch (`exp/gepa-reeval`,
`exp/gepa-adamast`, `exp/gepa-glitchmap`; the branch heads are the commits recorded in each result, whose `dirty`
flag only reflects the untracked dependency overlay built next to the checkout). Total spend including pilots and the restarted arm: $19.24.

#### With a strong diagnostic model: GPT-6 Luna (2026-12-02)

Same benchmarks, budgets and DEV300; only the diagnostic roles changed: GPT-6 Luna (reasoning effort medium) is
GEPA's reflection LM, every failure judge, and the builder of both taxonomies (rebuilt from the same base-program
traces). The task model stays GLM 5.3 Flash, now on `wafer/us` (open-inference stopped serving it), so all four arms,
GEPA included, were re-optimized here. A fourth arm runs GLITCHMAP 1.1 online: new modes found during the run are
certified on the last 60 minibatch runs and may then steer mutations.

| DEV300 accuracy, % | GEPA | + AdaMAST | + GLITCHMAP | + GLITCHMAP online |
|---|---|---|---|---|
| HotpotQA | 76.0 | 75.0 | 76.0 | 77.0 |
| IFBench | 88.8 | 89.0 | 89.2 | 87.9 |
| HoVer | 70.3 | 68.7 | 65.3 | 63.7 |
| **all 900 items, paired − GEPA** | | −0.8 [−3.0, +1.4] | −1.5 [−3.7, +0.6] | −2.2 [−4.4, +0.1] |

**Read it as: a strong judge does not change the picture, and single GEPA runs are noisier than per-item intervals
say.** On HoVer neither GLITCHMAP arm injected anything (no mode passed certification: 0 targeted mutations), so both
are plain GEPA re-runs, yet they land at 65.3 and 63.7 against 70.3, and their per-item intervals exclude zero
(−5.0 [−9.3, −0.7]). Per-item bootstrap intervals capture DEV sampling only, not the run-to-run variance of the
optimizer, which is several points here. Whole-run comparisons at one seed therefore cannot rank these methods;
GLITCHMAP is now developed with a proposal-level screen (`experiments/screens/`, one GEPA mutation at a time from the
same parent and traces, plain vs enriched reflection, with a second plain sample as the null).

What the run shows about the mechanisms: AdaMAST injected diagnoses into most mutations (HotpotQA 40, IFBench 43,
HoVer 97 occurrences); GLITCHMAP targeted 4 / 37, 3 / 17 and 0 / 50 mutations, and its causal check concluded once
(one "fixed", no "harm"; the rest no effect or inconclusive at minibatch size 3). Online found new candidates
(HotpotQA M.5 "Incomplete full-name answer", M.6; IFBench M.2 "Requested minimum sentence count not met") but none
stayed certified on 45–60 recent runs, and on IFBench it retired M.1 because, on the optimized program, it fired more
on passing than on failing runs. Cost: GEPA $5.07, + AdaMAST $5.35, + GLITCHMAP $4.48, + online $5.36 for the three
benchmarks; taxonomies $1.64; $22.43 in all. Evidence: [`results/xm-luna-20261202/`](results/xm-luna-20261202/)
(report, every run's per-item DEV results and code version, the Luna taxonomies, the three aborted starts and why).
The Luna-built AdaMAST taxonomy for HotpotQA did not pass AdaMAST's own gate (`review_required`, κ 0.159) and was used
as returned.

<details>
<summary><b>Earlier: smoke test on a constrained-writing task</b></summary>

90 items (induce / certify / DEV), one targeted mutation, GLM 5.3 Flash, $0.09 in total. The targeted child beat its
parent (+21.7 pp [+6.7, +38.3] pass rate) and the causal check attributed the gain to the targeted items, but against
plain reflection the difference was +3.3 pp [−6.7, +13.3]: no claim. Details and evidence:
[`results/smoke-20261129/`](results/smoke-20261129/), chart `assets/chart-smoke-*.png`.

</details>

## What is GLITCHMAP?

A tool for any method that improves an agentic system: prompt and program optimizers (GEPA, MIPROv2, OPRO), agent
search (AFlow, ADAS), RIDER-4D, or a person iterating by hand. Every such loop proposes candidates and reads them on
items, and what it has read already says where its programs fail. GLITCHMAP keeps that knowledge and gives it back as
plain callables, with no optimizer import:

| service (`glitchmap.failmap`) | question it answers |
|---|---|
| `FailureMap.record` / `record_many` | the one call a loop makes: candidate, item, score |
| `FailureMap.classes` / `order` | which items are dead, contested or unanimous across the candidates seen so far |
| `FailureMap.plan_rows` | which items a new candidate must be read on |
| `FailureMap.estimate` | its full score: read items as read, the rest imputed from a reference candidate |
| `confirm_failures` | is a failure stable, or a re-roll |
| `TaskMap.observe` / `save` / `load` (`glitchmap.taskmap`) | the same counts, kept across runs and optimizers of one task |
| `TaskMap.plan` / `paired_estimate` | rows to read from the carried classes; score = parent + shrunk audit shift |
| `TaskMap.fixability`, `make_fixability_sampler` | which training failures are worth a reflection call (GEPA sampler) |
| `TaskMap.ceiling`, `crossfit_leader` | rows nobody solves; the leader's score without the winner's curse |
| `fate.tier`, `fate.forecast` | how hard a failing item is: the history tier and rate (rank score, not a probability) |
| `fate.cold_start_tiers` | the same from k re-reads of one program, when a task has no earlier runs |
| `fate.fate_of`, `fate.fate_card` | the lever: defect / structural / dead-unconfirmed / flaky / program-dependent / regression, with loss shares |
| `fate.flip_rates`, `fate.regressions`, `fate.drift` | re-read noise of one program; items a change broke for sure; has the serving set-up moved |
| `referee.referee` | certify any taxonomy's codes against outcomes: lift, pass-fire, test–retest (gated); increment over history (reported) |
| `anatomy.gain_anatomy`, `anatomy.reread_share` | where an optimizer's gain sits (never / flaky / always solved by the seed); how much of what it "fixed" a re-read also fixes |
| `power.rule_check`, `power.certification_power` | can a decision rule pass on noise, can a perfect competitor pass it, what power it has, before a node pays |

Adapters are thin and live in `integrations/`: GEPA's evaluation policies (`gepa_control.MapEvaluationPolicy`, and
`CarriedMapPolicy` for a carried `TaskMap`) and MIPROv2's candidate evaluation (`mipro_control.MapMinibatchEvaluator`,
`patch_mipro`). Design note: [docs/GLITCHMAP2.md](docs/GLITCHMAP2.md).

The second layer is the 1.x certified failure taxonomy, now a report for the developer. It is built around five rules:

1. **Learn from contrast.** A failure is localized by the nearest correct output on the same input (another
   candidate, another program form, the gold answer, or the evaluator's feedback) and the first step where they diverge.
2. **Certify each mode, out of sample.** A mode is used only if independent annotators agree on it (per-mode κ, lower
   CI bound) *and* it fires more on failed than on correct runs (lift, lower CI bound) — deterministic signals too.
3. **Keep learning.** Failures no mode covers become candidate modes; silent modes retire; every change is versioned.
4. **Fix what pays, or stay out.** One mode per mutation, chosen by expected gain; it is injected only if its learned
   fix probability beats plain reflection's, so diagnosis that does not help switches itself off.
5. **Check that the fix was a fix.** A difference-in-differences test per mutation (items where the mode fired vs the
   rest) feeds that fix probability.

Evidence quotes are verified against the run, deterministic signals cost no model call, passing runs are not judged.

## Install

Not on PyPI. From the repository:

```bash
uv pip install -e /path/to/glitchmap           # or: uv add --editable /path/to/glitchmap
uv pip install -e "/path/to/glitchmap[dspy]"   # with the DSPy adapter
```

## Models

Every model call goes through one `LLM` protocol; the default is the configuration all experiments here used.

```python
from glitchmap import GLM_OPEN_INFERENCE, ModelConfig, default_llm

llm = default_llm()                                     # GLM 5.3 Flash, OpenRouter, provider open-inference, effort low
llm = ModelConfig(model="deepseek/deepseek-v4-flash", provider=None).make()
```

Environment: `OPENROUTER_API_KEY` (never logged), `GLITCHMAP_MODEL`, `GLITCHMAP_PROVIDER` (`""` = any),
`GLITCHMAP_BASE_URL`, `GLITCHMAP_REASONING`. Any object with a `json(system, user, schema)` method works as an `LLM`.
Errors: `ConfigError`, `LLMError`, `BudgetExceeded` (HTTP 402), `TaxonomyError`, all `GlitchmapError`.

## Quickstart

### Failure map

```python
from glitchmap.failmap import FailureMap

fm = FailureMap(item_ids)
fm.record_many("seed", seed_scores)                          # {item: score}: every read, from any loop
plan = fm.plan_rows(top=0.4, audit=0.1, exclude="cand-7")    # {"rows": [...], "strata": {...}}
fm.record_many("cand-7", read(cand_7, plan["rows"]))
print(fm.estimate("cand-7", reference="seed", plan=plan, audit_shift="js")["estimate"])
```

What will happen to a run's failures, and is a taxonomy worth its codes (round N):

```python
from glitchmap.fate import fate_card, flip_rates
from glitchmap.referee import Rollout, referee

card = fate_card(tm, "val", failed_items, flips=flip_rates(rereads), defects=audited_defects)
# {"dead_unconfirmed": {"n": 12, "loss_share": 0.31, "lever": "re-read under a second model or serving set-up ...", "items": [...]}, ...}

rep = referee([Rollout(i, ok, c1, c2) for i, ok, c1, c2 in judged],  # any judge's codes, read twice
              fates=fixed_later, tiers=tiers, rates=rates)              # optional: the increment over history
print(rep.summary())                                                    # which codes survive, and fate vs taxonomy
```

A map carried across runs of the same task (2.1; the evaluator use did not pass its test, see above):

```python
from glitchmap.taskmap import TaskMap

tm = TaskMap.load("hotpotqa.taskmap.json")                  # built from earlier runs, any optimizer
rows, audit = tm.plan("val", item_ids, audit=0.15)
est = tm.paired_estimate(item_ids, read(cand, rows), parent_vector, audit)
```

Inside an optimizer:

```python
# GEPA (gepa.optimize, or dspy.GEPA(gepa_kwargs=...))
from glitchmap.integrations.gepa_control import CarriedMapPolicy, MapEvaluationPolicy
policy = MapEvaluationPolicy(top=0.3, audit=0.23, audit_shift="js")   # CarriedMapPolicy(tm, ...): experimental
gepa_kwargs = {"val_evaluation_policy": policy, "callbacks": [policy]}

# MIPROv2 (dspy 3.x)
from glitchmap.integrations.mipro_control import MapMinibatchEvaluator, patch_mipro
restore = patch_mipro(MapMinibatchEvaluator(valset, mode="map", audit_rows=5))
try:
    best = dspy.MIPROv2(...).compile(program, trainset=trainset, valset=valset, minibatch=True)
finally:
    restore()
```

### Failure taxonomy

```python
from glitchmap import Glitchmap, Trace, Step

gm = Glitchmap(task="hotpotqa", task_description="multi-hop QA over Wikipedia")   # default_llm()

gm.fit(seed_traces, cert_traces=heldout_traces)   # induce from contrast pairs, certify blind on held-out runs
diags = gm.diagnose(batch)                        # triage + contrast-aware judge, verified evidence
plan = gm.plan(batch, diags, components=["summarize1", "answer"])
print(plan.mode_id, plan.rationale)
print(plan.feedback)                              # append to your reflection prompt

verdict = gm.record_outcome(plan, parent_scores, child_scores)   # causal check -> learned fix probability
gm.observe(batch, diags)                          # online taxonomy update
gm.taxonomy.save("taxonomy.json")                 # versioned, with lineage and certification numbers
```

A `Trace` is one run of one program form on one input: `inputs`, `output`, `score`, `gold`, `meta`, and `steps`
(`Step(component, inputs, output, error)`). Runs that share an `input_key` are contrasted.

### With GEPA / DSPy

```python
from glitchmap.integrations.gepa import GlitchmapEnricher, segment_dspy_batch
from glitchmap.integrations.dspy import DiagnosticFeedback

# gepa main (reflective_dataset_enricher hook, commit 3d081d54+), e.g. through dspy.GEPA(gepa_kwargs=...)
enricher = GlitchmapEnricher(gm, preprocess=lambda b: segment_dspy_batch(b, names))
dspy.GEPA(..., gepa_kwargs={"reflective_dataset_enricher": enricher, "callbacks": [enricher.callback()]})

# any gepa: a feedback metric that carries the current plan
dspy.GEPA(metric=DiagnosticFeedback(metric, gm), ...)
```

Full template: [`examples/gepa_dspy.py`](examples/gepa_dspy.py).

### Offline CLI

```bash
glitchmap fit --traces seed.jsonl --cert heldout.jsonl --out taxonomy.json --task hotpotqa
glitchmap diagnose --taxonomy taxonomy.json --traces batch.jsonl --out diagnoses.jsonl --triage failures
glitchmap show taxonomy.json      # modes, status, prevalence, lift and kappa with intervals
```

Trace format and a walk-through: [`examples/offline_cli.md`](examples/offline_cli.md).

## Claude Code plugin

`plugins/glitchmap` learns this project's recurring agent failure modes from its own Claude Code sessions.

```text
/plugin marketplace add daglar-dragomirov/glitchmap
/plugin install glitchmap@glitchmap
```

The hooks call a locally installed `glitchmap` (`uv tool install /path/to/glitchmap`, or set `GLITCHMAP_PYTHON`);
without it they do nothing. The plugin never installs anything or touches the network.

| | |
|---|---|
| Episodes | one per user turn: prompt, tool calls, final message; secrets redacted; stored in `.glitchmap/` (git-ignored) |
| Outcome labels | tests/builds/linters failing → passing; the user correcting or acknowledging the result; otherwise unlabeled |
| Who diagnoses | never the agent that failed: a background `glitchmap-diagnoser` subagent answers frozen job files — no API key, the session's own model — or an OpenRouter model (`backend: "provider"`) |
| Trust | every receipt validated against its schema, every quote checked against the episode |
| Certification | the offline test: two blind reading styles, per-mode κ and lift lower bounds |
| Reminders | at most one per turn, certified modes only; 20 % of sessions are a randomized holdout; `glitchmap live report` compares failure rates and switches off reminders that do not help |
| Blocking | none by default; `gate: "strict"` blocks a Stop once when the turn's last test run failed |

`glitchmap live status`, `glitchmap live report`, `.glitchmap/config.json` (`backend`, `reminders`, `holdout`, `gate`).
Design and rationale: [docs/PLUGIN-DESIGN.md](docs/PLUGIN-DESIGN.md). Status: unit-tested and tested through its own
shell launcher; under Claude Code in an isolated config directory the plugin loads and its hooks record episodes. A
Codex variant is not built.

## How it works

| Stage | What | Module |
|---|---|---|
| Contrast | pair each failed run with a correct output on the same input (or gold, or the evaluator's feedback); word-level diff; first divergent step aligned by canonical role | `contrast.py`, `roles.py` |
| Induce | several independent proposers on stratified subsets of contrast pairs → one consolidation | `induce.py` |
| Certify | ≥ 2 annotators (models and/or reading styles), blind; per-mode κ + bootstrap CI, lift + Newcombe CI, prevalence + Wilson CI; signals by lift; refine the modes annotators split on | `certify.py`, `stats.py` |
| Diagnose | certified signals in code; triage (`failures`, `all`, label-free `disagreement`); judge with optional contrast; quotes verified | `signals.py`, `judge.py` |
| Plan | target by expected gain; inject only if its fix posterior beats plain reflection (Thompson sampling) | `planner.py`, `feedback.py` |
| Verify | paired difference in differences, bootstrap CI, verdict fixed / harm / no effect / inconclusive | `causal.py` |
| Evolve | uncovered → candidate modes; silent → retired; `transfer(task)` carries role and system modes as provisional | `engine.py`, `taxonomy.py` |
| Live | episodes, labels, jobs, live certification, reminders with holdout | `live/`, `hosts/claude_code.py` |

The point-by-point comparison with AdaMAST (both its pip and plugin forms): [docs/ANALYSIS.md](docs/ANALYSIS.md).

## Development

```bash
uv sync --extra dspy
uv run ruff check src tests && uv run ruff format --check src tests
uv run pyright
uv run pytest --cov            # 89 tests, 91 % line coverage
```

CI runs the same on Linux and Windows (`.github/workflows/ci.yml`).

## Credits

GLITCHMAP re-designs ideas from AdaMAST (Cemri, Cojocaru et al., 2026, <https://www.alphaxiv.org/abs/2607.16387>)
and MAST (Cemri et al., 2025, <https://www.alphaxiv.org/abs/2503.13657>), and plugs into GEPA (Agrawal et al., 2025,
<https://www.alphaxiv.org/abs/2507.19457>) and [DSPy](https://github.com/stanfordnlp/dspy). No code from these
projects is included; the comparison stand installs AdaMAST, gepa and the GEPA team's `failure_taxonomy` separately.

License: MIT.
