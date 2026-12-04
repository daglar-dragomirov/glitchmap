# GLITCHMAP: verification, mechanism, applications, redesign — analysis of 2026-12-04

Scope: everything GLITCHMAP 2 has shown (screens G3, G4u, G4u-r), recomputed from raw logs; the mechanism; what else the
candidate × item matrix can be; a first-principles redesign; novelty against prior work; the cheapest evidence plan.

No paid model call was made. Nothing in `src/`, no process, branch, commit or orx run was touched.

**Labels.** [M] measured by a replay of this analysis (script named, all under `docs/fable-20261204/replays/`, outputs
under `docs/fable-20261204/out/`). [P] taken from an earlier file (named). [E] my estimate or my reading.

**Data.** 74 RIDER-4D GEPA states from the research server (14 benchmarks, task models GLM 5.3 Flash and Qwen3-14B),
the 4 G3 states, the 8 G4u / G4u-r evaluator logs, the 20 local whole runs of the rethink data, and MORPHEN's per-item
form scores (`PeachTrees/research/stage0-20261203/data/pf11_items.jsonl`). Local copies:
`docs/fable-20261204/data/` (`gepa_matrices.json.gz`, `g3g4.json.gz`, `labels.json`, `run_meta.json`,
`pareto_uids.json`).

---

## 0. Summary in ten lines

1. The headline numbers of G3 and G4u-r reproduce exactly. Two of the three claims built on them do not hold as worded.
2. **MIPROv2 claim does not hold as a map effect.** A constant predictor ("the candidate scores what the current
   reference scores", zero rows read) has MAE 3.0–3.9 pp against the map's 2.85 pp. The pre-registered rule
   (≤ 0.75 × 8.23) is passed by that constant. About 85–90 % of the 8.2 → 2.9 improvement is shrinkage to the incumbent.
3. **GEPA claim holds for estimation, not for "the same search at lower cost".** The estimates are accurate
   (rmse 1.0 / 1.24 pp) on these two tasks, but the map arm ran a different search: the three fully read warm
   candidates own GEPA's per-row fronts and were chosen as parent in 50–54 % of iterations (9–17 % in plain).
4. On the broad population (67 runs, 12 benchmarks) the library policy as shipped is **less accurate than a plain
   random subset of the same size**: 4.31 pp against 2.80 pp at 46 % of rows. With a shrunk audit shift it becomes
   1.86–2.23 pp. The fix is small and is the main code change proposed.
5. One full validation read is itself noisy: rerun sd 1.4–2.5 pp for the same program on the same rows. 68–98 % of
   that noise sits in the contested rows. Chasing estimator error below ~1.5 pp is chasing noise.
6. Item behaviour is a property of the task, not of the run: per-row solve rates correlate 0.91–0.95 between
   independent runs; rows no GEPA candidate ever solved are also failed by MIPROv2- and SIMBA-optimized programs and by
   MORPHEN's structural forms (HotpotQA: 0 of 26). By my reading 22 of 25 such HotpotQA rows are defective items.
7. A map carried over from earlier runs beats the in-run map: rmse 1.30 against 1.63 pp at equal rows, with no warm-up,
   and it stays accurate on the non-stationary Qwen runs where the in-run map fails.
8. The same carried map explains where the proposer's budget goes: a failure on a "dead" training row is repaired in
   5.1 % of cases against 29 % on hard rows; proposals whose failures are all dead are 14.8 % of proposals and bring
   1.2 % of the yield.
9. Not supported by replay: early stopping by patience, conservative return rules, calibrated imputation tables,
   learned row planners. The winner's curse is large on small validation sets (+8.7 pp at 45–50 rows) but it is a
   reporting problem; no return rule beats argmax on held-out rows.
10. **Recommendation:** change the object and the question. Not "a failure map that makes one run cheaper" but
    **a persistent task map: what is stable about a task across optimization runs, reused by the evaluator, the
    proposer and the report of every later run.** First decisive tests cost about $13.

---

## 1. Verdict on what GLITCHMAP 2 has shown

### 1.1 G4u / G4u-r (MIPROv2) — `v2_g4u_verify.py`

| Claim in the records | Recomputed | Verdict |
|---|---|---|
| pooled MAE of the search objective 8.23 pp (plain, n 23) → 2.85 pp (map, n 24) | identical [M] | number holds |
| bias +8.23 → +0.22 pp | identical [M] | number holds |
| DEV mean 73.83 vs 75.50 | identical [M] | holds; difference is inside noise (DEV300 se 2.4–2.8 pp [M]) |
| "the map removes the winner's curse of the minibatch" | see below | **does not hold as a map effect** |

What the logs actually say [M]:

- **A constant does as well.** "Predict the current reference's full score and read nothing" has MAE 3.42 / 3.61 pp
  (HotpotQA, on plain / map data) and 3.92 / 3.03 pp (HoVer). "Raw 35-row mean shrunk to the reference with weight
  35/300" has 3.4–3.8 pp on plain-arm data. The map's 2.85 pp is at most 0.6–1 pp better than reading nothing.
  The fixed rule of G4u (map MAE ≤ 0.75 × plain MAE = 6.17 pp) is passed by the constant.
- **The stock +8 pp "curse" is ordinary order statistics** of a 35-row mean (sd ≈ 7.3 pp) taken at its maximum, and it
  is harmless: MIPROv2 returns the best *fully evaluated* program, not the best minibatch mean.
- **The map objective is non-stationary.** While the reference is the default program the objective is about 15 pp
  lower than later (HotpotQA: 61.67 ± 0.37 for the first 5 trials, 76.72 ± 1.10 after; HoVer steps
  56.1 → 68.5 → 69.1 → 70.5 → 72.1 as the reference changes). Picks made under the default reference are off by
  −16.67 and −11.67 pp. A TPE sampler is being fed an objective that jumps when the reference is replaced.
- **"Never a row twice" never triggered.** All 57 trials per run were distinct programs, one trial each.
- **Selection did not improve.** Mean full score of promoted candidates is +0.5 (HotpotQA) and +1.4 pp (HoVer) over
  plain [E from the logs], inside noise. Within the promoted set the correlation objective ↔ full score is near zero
  or negative in both arms. HotpotQA map's returned program was found at the first full evaluation, when the map held
  one candidate and its "plan" was random rows.
- **Record error.** `docs/SCREENS.md` (line 559) says one *minibatch* raised in the HotpotQA plain rerun. The
  evaluation that raised and scored 0.0 was the last **full** evaluation (300 rows): plain has 12 valid full
  evaluations, map 13, which is the whole difference 5,595 vs 5,895 rows.

Plain statement: in MIPROv2 the map is a shrinkage-to-incumbent estimator. That is a legitimate and nearly free trick,
but it is not evidence that planned rows or a failure map do anything there.

### 1.2 G3 (GEPA) — `v1_g3_verify.py`

| Claim | Recomputed | Verdict |
|---|---|---|
| 46 % of validation rows read | identical [M] | holds |
| rmse 1.007 (HotpotQA) / 1.237 pp (HoVer), bias −0.30 / −0.37 | identical; replayed estimates equal the saved ones [M] | holds; HoVer is over 9 candidates, not 10 |
| ratios 1.685 / 1.791 against the 1.75 gate | identical [M] | see below |
| "returned program in the real top 3" | true [M] | near-tautological: the top 3 by estimate are read in full and the best real one is returned |
| "the same search at 46 % of the validation cost" | no | **does not hold** |

- **The 1.685 gate miss is arithmetic, not substance.** Three full warm reads, then 138 rows, 18 validated candidates
  and the map arm's own proposal overhead (24.2 calls per validated candidate against 17.4 in plain) give exactly
  1.685. At plain's overhead the same design gives 1.745; with one warm read 1.855; the asymptote is 2.04 [M].
- **Confound: parent selection changed.** GEPA's per-row Pareto front is built from read rows only. The three fully
  read warm candidates therefore own most fronts: end-of-run front membership on HotpotQA is 222 / 228 / 276 rows for
  the warm candidates against a mean of 113 for later ones (plain: later mean 254). A warm candidate was chosen as
  parent in 34/68 = 50 % (HotpotQA) and 21/39 = 54 % (HoVer) of map iterations, against 9 % and 17 % in plain [M].
  The two arms differ in the search, not only in its cost.
- **Latent adapter bug.** `GEPAResult.val_aggregate_scores` / `best_idx`, and therefore the program `dspy.GEPA` would
  return, use the raw mean over read rows, not the policy's estimate (HotpotQA: raw max 0.848 against a real 0.7833).
  In G3 the argmax happened to coincide and `loop.py` picks from estimates anyway, so the result stands; any user of
  the adapter through `dspy.GEPA` gets the wrong program reported.
- **`audit_flips` is computed and never used.** The documented "read in full on excess flips" does not exist in code.
- **Planned reading does add information in GEPA** (unlike MIPROv2): "child = parent's estimate, no rows" has rmse
  4.95 / 3.02 pp against the map's 1.0 / 1.24 [M]. A raw random subset of the same 138 rows would have about 2.6 pp
  [E, binomial with finite-population correction]. No random-rows arm existed in the live run.
- **DEV.** "+4.17 over plain@50" is one HoVer pick (validation → DEV −3.0); DEV300 binomial se is 2.4–2.8 pp. Not an
  effect. Per-item DEV rows were not saved.

### 1.3 What generalises — `e1_estimators.py`, `e1b_per_run.py`, `e3_budget_curve.py`

The two G3 tasks are the map's best case. On every saved run read in full with ≥ 100 validation rows
(67 runs, 12 benchmarks) at 46 % of rows [M]:

| Policy | rmse pp [95 % over runs] |
|---|---|
| raw mean of a random subset, no map (analytic) | 2.80 |
| **library as shipped** (top 40 % by pool variance + 10 % audit, unread = parent) | **4.31 [2.78, 5.73]** |
| random rows, unread = parent, no shift | 4.70 [3.53, 5.95] |
| random rows + classical difference estimator (shift 1.0) | 2.27 [2.13, 2.44] |
| library rows + positive-part James–Stein audit shift | 2.23 [1.98, 2.50] |
| top 30 % + audit 23 % of the rest + JS shift | **1.86 [1.66, 2.06]** |

The library fails where "an unread row equals the parent" is false: Qwen3-14B HotpotQA runs (rmse 8–9.5 pp, bias −7
to −8; the best candidate is +38…+46 pp over the seed), PUPA stock runs (19–22 pp; children collapse and the metric
goes down to −2.5, which `estimate` clips to 0), and failing searches (NATURAL PLAN, LiveBench, BFCL: bias +2…+5).
With the shift the worst groups recover: PUPA 11.04 → 3.50, Qwen runs 6.36 → 3.22 [M, `e1_estimators_quick.txt`,
4 draws].

Honest size of the effect: with the bias repaired, the map's estimate is **20–35 % more accurate than a raw random
subset of the same size** (1.86–2.27 against 2.80), which is worth roughly 1.5× fewer rows at equal error
(raw at 30 % of rows: 3.95; map at 20 %: 3.71) [M]. Selection is insensitive to all of this: completing the top 3 by
estimate returns a real top-3 candidate in 96–100 % of replays for every policy (regret ≤ 0.2 pp) [M].

### 1.4 The noise floor — `e3_budget_curve.py` part A, `e10_noise_by_class.py`

The same seed program, same rows, same task model, evaluated in independent runs [M]:

| Benchmark | evaluations | rows on which two evaluations disagree | rerun sd of a full mean (from per-row variance) | sd of the full mean across runs |
|---|---|---|---|---|
| HotpotQA (300 rows) | 15–16 | 12.3 % | 1.42 pp | 1.49 pp |
| HoVer (300) | 3–4 | 20.9 % | 1.85 pp | 2.87 pp |
| IFBench (300) | 4 | 11.6 % | 1.39 pp | 3.08 pp |
| LiveBench (121) | 5 | 15.2 % | 2.51 pp | 4.56 pp |

(The last column is an sd over 4–5 runs for three of the benchmarks and may include contract or provider
differences; the per-row figure is the conservative one.)

The "truth" every estimate is scored against is one draw with a rerun sd of 1.4–1.9 pp on 300 rows (GLM samples at
temperature 0.6). The map's 1.0–1.9 pp error is of the same size. Two consequences: the 2.5 pp gate of G3 is close
to what the noise allows at all, and GEPA's late progress (second half of the budget: +1.9 pp honest, §2.4) is
at the scale of one read's noise.

---

## 2. First principles: is the current form the right one?

### 2.1 What the evidence supports, stripped of the current design

1. **Outcomes are a property of the item.** Per-row pool solve rates correlate 0.91 (HotpotQA), 0.94 (HoVer), 0.95
   (LiveBench), 0.86 (AIME), 0.66 (IFBench) between independent runs with the same task model; P(dead in run B | dead
   in run A) is 88 / 72 / 82 / 75 / 57 % [M, `e4_cross_run_items.py`]. On training rows the half-vs-half correlation
   is 0.92–0.93 (HotpotQA, HoVer) [M, `e9_reflection_minibatch.py`]. Across task models it weakens: 0.67 (HotpotQA),
   0.39 (IFBench).
2. **It is also independent of the optimizer and of the kind of intervention.** The GEPA pool's solve rate correlates
   0.75–0.86 with the per-row score of MIPROv2- and SIMBA-optimized programs. Rows that no GEPA candidate of any run
   solved: pooled over 7 benchmarks, the GEPA / MIPROv2 / SIMBA programs solve 0.0 / 3.5 / 7.0 % of them, and
   MORPHEN's two structural forms add almost nothing (any optimizer, any form: 12.3 % [6.1, 23.2], 7 of 57;
   HotpotQA 0 of 26) [M, `e8_frontier_bridge.py`].
3. **A child is its parent on most rows, and flips are predictable.** P(child solves | parent failed) is 8.8 / 20.8 /
   50.9 / 78.3 % for pool solve rate 0 / (0, .25] / (.25, .75] / (.75, 1); P(child solves | parent solved) is 47.4 /
   73.6 / 91.6 / 96.8 % [M, `e1_estimators.py`]. The table is similar across benchmarks.
4. **The search happens in a minority of rows.** Dead / unanimous / contested = 28.6 / 49.3 / 22.2 % after 3
   candidates and 18.7 / 30.5 / 50.8 % after 20 (HotpotQA) [M, `e4`]. Half of the failures of the best programs fall
   on rows solved by < 2 % of all candidates.
5. **Noise lives in the same rows.** 68 % (HotpotQA), 87 % (HoVer, IFBench), 98 % (LiveBench) of the rerun variance of
   a full read comes from the contested rows; never-solved rows carry 0 % [M, `e10`].
6. **Validation is the cost centre.** Full validation reads are 80.5 % (mean) / 86 % (median) of all metric calls of a
   GEPA run [M, `out/e12_validation_share.txt`].
7. **Text diagnoses did not help; planned reading plus imputation does** [P, `docs/SCREENS.md`,
   `docs/RETHINK-FABLE-20261203.md`].

### 2.2 What is wrong with the current form

The in-run failure map learns facts 1–5 again in every run, from three expensive warm reads, and uses them for one
purpose (fewer validation rows), with an estimator that is biased whenever the search is moving fast. Its net gain
over a raw random subset is 20–35 % in error. That is a real but small result in a crowded field (§5). The same
facts are stable enough to be learned once and are useful to at least two other consumers. The current form is
therefore not the strongest one.

### 2.3 Three transformed versions

#### T1 — The persistent task map (recommended)

- **What it is.** One object per (task, task model): every (item, score) observation from every run, optimizer and
  split role, kept on disk. Three consumers read it. The *evaluator* reads contested and unknown rows, audits the
  rest and scores a candidate as parent plus a measured difference. The *proposer* stops spending reflection calls
  on failures the map calls dead. The *report* gives the ceiling implied by never-solved rows and a cross-fitted
  leader score. The research question changes from "can a failure map make one run cheaper?" to "what about a task
  is stable across optimization runs, and how much of each later run can be skipped?"
- **One-sentence claim.** *Item-level outcomes of prompt optimization are a property of the task, not of the run: a
  map carried from earlier runs tells a new run which rows are unfixable, which are settled and which carry all the
  signal and all the noise, and reusing it halves validation cost from the first proposal, steers reflection to
  failures with a six-fold higher repair rate, and makes the reported score honest.*
- **Evidence for.**
  - Evaluator: leave-one-run-out portable map against the in-run map at the same rows per candidate, 5 benchmarks
    × 2 task models, 44 runs: pooled rmse **1.30 vs 1.63 pp** (raw subset 2.07). No warm-up: whole-run validation
    rows 57 % vs 67 % of full reading on HotpotQA. On the Qwen runs where the in-run map is biased: 0.59 vs 1.67
    (HotpotQA) and 0.88 vs 1.90 (IFBench) [M, `e11_portable_map.py`]. The proposed module reproduces this through its
    public API: pooled 1.49 pp when candidates 1–2 are scored too [M, `e13_taskmap_module_check.py`].
  - Proposer: §3.2 (repair 5.1 % vs 29.0 %; 14.8 % of proposals for 1.2 % of the yield).
  - Report: §3.3, §3.4.
- **Evidence against / risks.**
  - Weak across task models (0.67 / 0.39): a new model needs a fresh audit, the old map is only a prior.
  - Provider change (GLM moved to wafer/us on 1 Dec) is an untested shift of the same kind.
  - A continuous metric with penalties (PUPA) makes 95 % of rows "contested" under a pass/fail rule: no saving
    there until classes are defined on score variance [M, `e11`].
  - The proposer effect is observational (random minibatches, stratified by benchmark × number of failures ×
    parent-is-best: acceptance −26.7 pp [−31.7, −21.8]); it is not yet an intervention.
  - The first run on a task gets nothing; the claim is about the second and later runs. In this project that is
    almost every run (74 GEPA runs on 14 tasks so far).
- **Cheapest decisive tests.** §6, P1 (randomised repair-rate test, ≈ $2) and P2 (second-run GEPA with the carried
  map, 2 tasks, ≈ $11).

#### T2 — Fixability routing: the map as the proposer's guide, not the evaluator's

- **What it is.** Keep only the training-side map and one decision: which failures are shown to the reflection
  model. Minibatches are drawn so that at least one failure is on a hard row and none of the slots is wasted on a
  dead row.
- **One-sentence claim.** *A fifth of the failures a reflective optimizer is shown cannot be repaired by any
  instruction (repair rate 5 %), and a cross-run map removes them at no cost.*
- **Evidence for.** §3.2. Largest effect size in this analysis, present separately in HotpotQA, HoVer and IFBench.
- **Evidence against.** The saving is bounded: 14.8 % of proposals, and proposals are the cheap part of the budget
  (validation is 80 %). Related attempts to steer the reflection minibatch report inconsistent final gains
  (Chen et al. 2026; Arutchev & Jiang 2026, §5). One seed cannot resolve a 4 pp change in acceptance rate.
- **Cheapest decisive test.** P1 in §6.

#### T3 — The solvability audit: what optimization cannot fix and cannot see

- **What it is.** No method; a measurement applied to any saved matrix. Three numbers per benchmark: the ceiling
  implied by never-solved rows, the rerun noise of a full read, the winner's curse of the reported best.
- **One-sentence claim.** *On standard prompt-optimization benchmarks a measurable share of the remaining error is
  out of reach of every optimizer and every inference-time form, and differences between optimizers are within the
  noise of one validation read; both follow from the matrix alone.*
- **Evidence for.** HotpotQA: 25 rows (8.3 %) never solved by 316 candidates of 25 runs, ceiling 91.7 % against a mean
  best of 77.0 %; LiveBench 8.3 %, HoVer 2.0 % [M, `e4`]. By my reading of question and gold answer, 22 of the 25
  HotpotQA rows are item defects (§3.3) [E]. Winner's curse +1.33 pp at ≥ 100 rows and +8.74 pp at 45–50 rows
  [M, `e5`].
- **Evidence against.** The winner's-curse half is already published (Hu & Tang 2026; Lumer et al. 2026); label-error
  audits are established (Northcutt et al. 2021; Vendrow et al. 2025). What is new is only the optimizer- and
  form-invariance of the dead rows. Not enough for a paper; right as a section and as hygiene for all three projects.
- **Cheapest decisive test.** Free: inspect the never-solved rows of the other benchmarks with predictions in hand
  (the saved states hold no predictions; a rerun of ~60 rows per benchmark is under $0.10).

### 2.4 Formulations considered and rejected by replay

| Idea | Replay | Result |
|---|---|---|
| Learned / calibrated imputation: E[child \| parent outcome, pool rate] from other benchmarks | `e1_estimators.py` | no pooled gain without the shift (4.24 vs 4.31); intervals too narrow (z sd 2–3) |
| Planner by predictive variance instead of pool variance | `e1_estimators.py` | no gain (4.21) |
| Early stopping when the honest leader score is flat for m candidates | `e5_honest_progress.py` | m = 5: 68 % of budget, loses 2.14 pp honest [0.94, 3.80]; 34 % of runs lose > 1 pp. The second half of the budget is honestly productive: +1.91 pp [+1.07, +2.83] |
| Conservative return rules (champion by z, seed-unless, lineage-shrunk) | `e7_return_rules.py` | none beats argmax on held-out rows; champion z = 1: −2.85 pp on small sets, −0.52 on large |
| Structural interventions as the cure for dead rows (bridge to MORPHEN) | `e8_frontier_bridge.py` | no: forms solve 3.5–8.8 % of them; forms help on contested rows only |
| Map as a MIPROv2 objective | `v2_g4u_verify.py` | equals shrinkage to the incumbent |

### 2.5 Recommendation

**T1.** It keeps everything the evidence supports (stable item structure, planned reading, imputation from the
parent), drops what it does not (text diagnoses, MIPROv2 mechanism claim, in-run warm-up), contains T2 and T3 as its
second and third consumers, and its central fact — the map transfers across runs, optimizers and intervention types
— is the one I could not find in prior work (§5). It also pays inside the sister projects at once: every RIDER-4D arm
is a later run on a task whose map already exists.

---

## 3. Unexpected applications, ranked

Ranking is by expected value for a strong paper: effect size × how new × how cheap to make paper-grade.

| # | Application | Replay | Result | Status |
|---|---|---|---|---|
| 1 | Map carried across runs (evaluator) | `e11`, `e13` | rmse 1.30 vs in-run 1.63 vs raw 2.07 pp; no warm-up | supported |
| 2 | Reflection minibatch routing (proposer) | `e9` | repair 5.1 % vs 29.0 %; 14.8 % of proposals carry 1.2 % of yield | supported, observational |
| 3 | Broken items / label noise | `e4`, `e8`, reading | 22 of 25 never-solved HotpotQA rows defective [E] | supported, small n |
| 4 | Honest reporting without a held-out set | `e5`, `e7` | curse +1.33 pp (≥ 100 rows), +8.74 pp (< 100) | supported; partly published by others |
| 5 | Replicate where the noise is | `e10` | 68–98 % of rerun variance in contested rows | supported as variance accounting; estimator untested |
| 6 | What an optimizer cannot fix; bridge to MORPHEN | `e8` | dead rows invariant to optimizer and form | supported |
| 7 | Role inside RIDER-4D | `e7`, `e11`, `e12` | answers S1b; validation is 80 % of calls | supported |
| 8 | Transfer across task models | `e4` | 0.67 / 0.39 | weak |
| 9 | Early stopping | `e5` | loses 1–2 pp | **not supported** |
| 10 | Safer return rule | `e7` | none beats argmax | **not supported** |
| 11 | Cheap benchmarking of optimizers, regression triage in CI, test-time selection | — | not replayed | untested |

### 3.1 Map carried across runs — the best one, argued in depth

Why it is the best: it is the only application where the measured effect, the size of the saving and the novelty all
point the same way.

- *Effect.* The in-run map needs three full reads to know anything and then classes rows from 3–20 candidates. The
  carried map knows the classes before the first proposal, from hundreds of candidates. At the same rows per
  candidate it is more accurate in 5 of 7 benchmark × model groups and pooled (1.30 vs 1.63 pp) [M, `e11`]. On the
  two mature GLM cases the in-run map is still slightly better per candidate once it is warm (HotpotQA 1.46 vs 1.75,
  HoVer 1.12 vs 1.25); there the carried map wins on whole-run cost, not on per-candidate error.
- *Robustness.* The in-run map's failure mode is a fast-moving search (child ≠ parent on many rows). The carried
  classes do not depend on the run's own trajectory: Qwen HotpotQA 0.59 vs 1.67 pp, Qwen IFBench 0.88 vs 1.90 [M].
- *Size.* Validation is 80–86 % of a GEPA run's metric calls [M, `e12`]. Reading 42–65 % of rows from the first
  proposal, with no warm-up, removes a third to a half of the run's cost, or buys that many more candidates.
- *Safety.* With an empty map every row is "unknown" and the plan is a full read (tested,
  `proposed/test_taskmap.py`). The audit shift protects against a stale map.
- *Honest limits.* The 5–95 % band keeps 44–62 % of rows; a tighter band saves more and has not been tuned (tuning it
  on these matrices and reporting the best would be a maximum over a search). The carried map has a small negative bias (−0.5 to −0.8 pp) because the James–Stein factor shrinks a
  real positive shift; `shrink="full"` is unbiased at higher variance. The 95 % interval of the proposed estimator
  covers the full read in only 55–72 % of candidates [M, `e13`]; it must not be used as a gate yet.

### 3.2 Reflection minibatch routing — `e9_reflection_minibatch.py`

GEPA's minibatch ids index the *training* rows. (A first version of this replay joined them to validation rows and
was wrong; it was discarded and is not reported.) The training-side map is built from the traces: every parent and
child score on a training row, in all runs of one benchmark. For each run, rows are classed from the other runs only.

3,175 proposals in 72 runs, minibatch of 3 rows [M]:

| Training-row class (from other runs) | share of minibatch rows | parent fails | **repair rate** P(child solves \| parent failed) | break rate |
|---|---|---|---|---|
| dead (≤ 5 % solved) | 9.2 % | 98.8 % | **5.1 % [3.4, 7.1]** (n 875) | — |
| hard (5–50 %) | 31.9 % | 77.3 % | **29.0 % [24.0, 34.6]** (n 2,367) | 22.3 % |
| easy (> 50 %) | 50.1 % | 22.1 % | 44.2 % [33.7, 62.6] (n 1,060) | 5.7 % |

19.0 % of all failures shown to the reflection model are on dead rows.

| Proposals | share | accepted | child better than parent | yield, pp of validation per proposal |
|---|---|---|---|---|
| all | 100 % | 32.5 % | 19.4 % | 0.342 |
| every failure on a dead row | 14.8 % | 8.7 % [5.5, 12.7] | 4.5 % | 0.029 [0.009, 0.056] |
| ≥ 1 failure on a hard row | 62.0 % | 34.7 % | 21.1 % | 0.418 [0.356, 0.497] |
| no failure on a hard row | 30.0 % | 25.6 % | 14.7 % | 0.196 [0.144, 0.253] |

Contrast "every failure dead" minus the rest, stratified by benchmark × number of failures × parent-is-current-best
(a strong parent fails mostly on dead rows *and* is harder to improve): accepted −26.7 pp [−31.7, −21.8], yield
−0.35 pp [−0.42, −0.27]. Skipping the reflection when every failure is dead saves 14.8 % of proposals and loses 1.2 %
of the yield and 4.0 % of kept children. HotpotQA alone: 14.2 % of proposals, 3.3 % accepted, 0.1 % of the yield.

If every minibatch held at least one hard failure the yield per proposal would rise from 0.342 to about 0.42 pp
(+22 %) [E, observational extrapolation].

### 3.3 Broken items — `e4_cross_run_items.py`, `e8_frontier_bridge.py`, and reading

HotpotQA validation: 25 of 300 rows were never solved by any of 316 candidates in 25 runs. I read their question and
gold answer (predictions are not saved, so this is my judgement of the item alone) [E]:

- 11 are gold-format artefacts under exact match: full legal names where the question uses the common name
  ("Jonathan Allen Lethem", "Ferlin Eugene Husky", "Ronald Eugene Rivera", "Franco Egidio Malerba",
  "Boris Nikolaevich Delaunay"), a unit glued to the number ("61 sqkm"), a clause instead of an entity ("located in
  Frankfurt", "Kapoor (born 27 November 1967)"), a misspelt gold ("Dharmatama"), quotes inside the gold.
- 11 are ill-posed or unscorable: garbled questions, free-form explanations, questions with many valid answers
  ("Which civil rights activist was killed by the Ku Klux Klan?", "Where is Belle Isle located?").
- 3 look like genuine model failures.

So 22 of 25 (88 %) are defects of the item, not of the program. They cap every program at 91.7 % and hold half of the
best programs' remaining failures. This is a free by-product of any saved matrix. It is a small sample from one
benchmark; treat the 88 % as a lead, not a rate.

### 3.4 Honest reporting — `e5_honest_progress.py`, `e7_return_rules.py`

Cross-fitting on the validation rows (leader chosen on 4/5 of rows, scored on the remaining 1/5, 20 partitions)
needs no extra model call.

- ≥ 100 rows (67 runs): winner's curse of the final pick **+1.33 pp [1.05, 1.65]**.
- < 100 rows (16 runs: AIME, GPQA, BFCL, BIRD, NATURAL PLAN, ToolHop): **+8.74 pp [6.09, 11.59]**; apparent gain over
  the seed +15.63 against honest +6.89 [2.17, 11.48]; the argmax is honestly below the seed in 31 % of runs.
  Per benchmark: BIRD +13.5, GPQA +10.6, AIME +9.5, NATURAL PLAN +7.6, ToolHop +5.0.
- No return rule repairs it (§2.4). The curse is a reporting problem.

This answers RIDER-4D's open question S1b ("how optimistic is argmax-on-validation, and which return rule repairs
it?") and argues against the planned one-standard-error return rule: on these matrices it costs 0.5–2.9 pp.
(The "oracle" line in `out/e7_return_rules.txt` is a selection on the test fold and must not be quoted as a bound.)

### 3.5 Replicate where the noise is — `e10_noise_by_class.py`

Spending one pass only on contested rows (1.7–2.9 reads each) would lower the rerun sd of the seed's score from 1.42
to 0.76 pp (HotpotQA) and from 1.39 to 0.76 (IFBench), before the error of imputing the settled rows (0.5–0.8 pp);
combined, about 1.10 vs 1.42 and 0.91 vs 1.39 [E from M]. The design rule "never read a row twice" is therefore the
wrong invariant for a stochastic task model: a second read of a contested row is worth more than a first read of a
settled one. Only the seed program has replicates, so the estimator itself is untested.

### 3.6 Roles in the sister projects

- **RIDER-4D.** (a) Every arm is a later run on a mapped task: use the carried map for validation. (b) S1b is answered
  (§3.4): report cross-fitted scores, keep argmax. (c) Six of its 13 benchmarks have 45–50 validation rows; on those
  the reported best is inflated by 5–13 pp and honest progress after 25 % of the budget is indistinguishable from
  zero [M, `e5`]. That matters more for RIDER-4D's design than any evaluation saving.
- **MORPHEN.** On contested rows "any structural form solves" is 84–90 % against 66–69 % for the program as optimized
  (an oracle union, not a method); on dead rows forms add nothing and on settled rows they can only lose (MIPROv2
  `liquid`: 78.9 % against 98.4 %) [M, `e8`]. MORPHEN's whole headroom lives in the contested class; a map of
  validation rows says how large that class is per benchmark before any form is run.

---

## 4. Implementation

### 4.1 Defects found in `src/glitchmap` (not edited)

| # | Where | Defect | Consequence | Fix |
|---|---|---|---|---|
| 1 | `failmap.estimate` | unread rows take the parent's value with no correction | bias wherever the search moves: pooled rmse 4.31 pp, worse than a raw subset (2.80) [M] | audit shift with James–Stein shrinkage: 2.23 pp at the same rows [M] |
| 2 | `failmap.estimate` | imputed values clipped to [0, 1] | wrong for metrics with penalties (PUPA down to −2.5) | clip to the metric's range |
| 3 | `failmap.estimate` | divides by `len(vec)`; items missing from the reference leave the denominator | silently changes the estimand | read such rows or raise |
| 4 | `failmap.audit_flips` | returned, never acted on | documented safeguard does not exist | either implement "read in full on excess flips" or delete the claim |
| 5 | `failmap.item_class` | third branch unreachable | dead code | remove |
| 6 | `failmap.informativeness` | variance over read values only | a row read by 2 candidates ranks like one read by 20 | add the count, or use the carried class |
| 7 | `failmap` | O(items × candidates) recomputation per call | slow on long runs | incremental per-item counters (as in `taskmap.ItemStat`) |
| 8 | `gepa_control.MapEvaluationPolicy` | per-row front built from read rows only | warm candidates own the fronts; parent selection changes (50–54 % vs 9–17 %) [M] | write the imputed vector for unread rows into the state before the front update, or select parents from estimates |
| 9 | `gepa_control` | `GEPAResult.best_idx` uses raw subset means | `dspy.GEPA` returns the wrong program (0.848 raw vs 0.7833 real) [M] | override `get_best_program` consumers; report from `get_valset_score` |
| 10 | `gepa_control` | warm = 3 full reads | a quarter of a short run's validation budget | carried map: warm = 1 (the seed) |
| 11 | `mipro_control.MapMinibatchEvaluator` | objective depends on the current reference | jumps of ~15 pp when the reference changes, fed to TPE [M] | freeze the reference per study or report it as shrinkage; do not claim a map effect |
| 12 | tests | no test for negative-range metrics, missing reference rows, ragged reads, the front, `best_idx` | defects 2, 3, 8, 9 passed the suite | see `proposed/test_taskmap.py` for the first two |

### 4.2 Proposed code

`docs/fable-20261204/proposed/taskmap.py` (new module, about 230 lines, standard library only) and
`docs/fable-20261204/proposed/test_taskmap.py` (14 tests, all pass, no model call).

- `TaskMap.observe / observe_many / save / load` — persistent per-item counters by role (`train`, `val`) and run.
- `TaskMap.item_class` — dead / settled / contested / unknown (unknown below 6 observations).
- `TaskMap.plan` — read contested and unknown rows, audit a random share of the rest; a full read when the map is empty.
- `TaskMap.paired_estimate(items, read, base, audit_ids, shrink="js" | "full" | "none")` — parent plus shrunk shift;
  metric-range clipping; raises on rows it cannot impute; returns mean, vector, shift, shrinkage and a standard error.
- `TaskMap.fixability` and `make_fixability_sampler` — a drop-in `gepa` `BatchSampler` (GEPA already exposes
  `batch_sampler=`) that replaces dead rows in a reflection minibatch.
- `TaskMap.ceiling` — never-solved rows with enough observations, for inspection.
- `crossfit_leader` — the honest score of the argmax, from the matrix alone.

Replay of the module itself on real matrices, leave-one-run-out [M, `e13_taskmap_module_check.py`]:

| Benchmark (GLM) | rows read | rmse | bias | leader: apparent → cross-fitted |
|---|---|---|---|---|
| HotpotQA, 15 runs | 52.5 % | 1.64 pp | −0.78 | 77.44 → 76.46 |
| HoVer, 4 runs | 64.5 % | 1.22 pp | −0.64 | 74.00 → 72.37 |
| IFBench, 4 runs | 41.8 % | 0.79 pp | −0.50 | 94.02 → 93.32 |
| LiveBench, 5 runs | 62.8 % | 1.68 pp | +0.92 | 78.00 → 75.36 |

Sampler smoke test: 120 ids drawn, 0 dead, all 24 live rows covered.

Known limits of the proposal, stated so they are not rediscovered: the interval under-covers (55–72 %); classes use a
pass/fail threshold, so continuous metrics need a variance-based rule; the GEPA evaluation-policy glue for defect 8 is
described here but not written, because the clean fix needs a hook in `GEPAState.update_state_with_new_program` and
I could not test it without a live run.

Sketch for defect 8 and 9 (untested):

```python
class CarriedMapPolicy(EvaluationPolicy):
    def get_eval_batch(self, loader, state, target_program_idx=None):
        self._read, self._audit = self.map.plan("val", list(loader.all_ids()), audit=0.15, rng=self.rng)
        return self._read
    def on_evaluated(self, state, idx, scores):            # call from the loop after the valset evaluation
        base = self._vec[state.parent_program_for_candidate[idx][0] or 0]
        est = self.map.paired_estimate(self._items, scores, base, self._audit)
        self._vec[idx], self._est[idx] = est.vector, est.mean
        state.prog_candidate_val_subscores[idx] = dict(est.vector)   # fronts now see every row
        self.map.observe_many("val", scores, run=self.run_id)        # only rows actually read
    def get_valset_score(self, idx, state): return self._est[idx]
    def get_best_program(self, state): return max(self._est, key=self._est.get)
```

### 4.3 Estimator and planner, by replay

- **Shift.** Positive-part James–Stein on the mean audit residual is the best simple rule on ≥ 100-row sets (2.26 vs
  2.59 for shift 1.0 and 2.88 for an empirical-Bayes variant at the library's rows). On < 100-row sets it hurts (6.09
  vs 5.10): use no shift, or do not use the map, below 100 rows [M, `e1_estimators_quick.txt`].
- **Rows.** More audit, less top: top 30 % + audit 23 % of the rest (1.86 pp) beats top 40 % + audit 10 % (2.23 pp)
  at the same 46 % of rows [M, `e3`]. The library's split under-audits.
- **Pairing matters as much as row choice.** Random rows with the difference estimator reach 2.27 pp; the map's row
  choice adds the step to 1.86. Row choice helps mature searches (HoVer 1.76 vs 2.64) and hurts moving ones (Qwen 3.22
  vs 2.43, PUPA 3.50 vs 2.41) [M, `e1`]. Carried classes remove that weakness (§3.1).
- **Budget curve** (`e3`): map + JS at 20 / 30 / 46 / 60 % of rows: 3.71 / 2.91 / 1.86 / 1.36 pp; raw subset:
  5.17 / 3.95 / 2.80 / 2.11.
- **Not done:** PPS sampling with a Horvitz–Thompson estimator, interval calibration, an adaptive audit, the final
  10-draw run of `e1_estimators.py` (the table quotes the 4-draw run), a MIPROv2-style replay on real matrices.

---

## 5. Novelty against prior work

Every paper below was opened (arXiv abstract page, ACL Anthology, JMLR or the NeurIPS site) and authors, date and venue
were read from the page. Where the page names no venue I give none. Searches were run on 2026-12-04; "not found" means
not found by these searches.

**Fewer evaluation rows inside prompt optimization.**
- Dong, Wang, Lin, Hassan, *Model Performance-Guided Evaluation Data Selection for Effective Prompt Optimization*
  (IPOMP), Findings of ACL 2025. Selects and iteratively replaces evaluation examples by model performance.
  <https://www.alphaxiv.org/abs/2505.10736>
- Nian, Peng, Shang, Park, Fang, *Submodular Evaluation Subset Selection in Automatic Prompt Optimization* (SESS),
  arXiv, January 2026. Static submodular subset. <https://www.alphaxiv.org/abs/2601.03493>
- Ma, Li, Liu, Wang, Chen, Guo, Tang, *Select Smarter, Not More: Prompt-Aware Evaluation Scheduling with Submodular
  Guarantees* (POES), arXiv, April 2026. Online subset by IRT discrimination plus coverage; 20 selected examples match
  30–50 random ones. **Closest to the in-run planner.** <https://www.alphaxiv.org/abs/2604.11328>
- Zhou, Cheng, *Explore More, Validate Less: Efficient Reflective Prompt Optimization*, arXiv, October 2026. Candidates
  enter the pool on minibatch evidence; full validation only for a selected few; scores are not imputed.
  **Closest to the GEPA use.** <https://www.alphaxiv.org/abs/2610.27367>
- Racing and bandits: Pryzant, Iter, Li, Lee, Zhu, Zeng, EMNLP 2023 (<https://www.alphaxiv.org/abs/2305.03495>);
  Shi, Yang, Chen, Li, Yang, Shen, arXiv 2024 (<https://www.alphaxiv.org/abs/2402.09723>); Zehle, Schlager, Heiß,
  Feurer, *CAPO*, arXiv 2025 (<https://www.alphaxiv.org/abs/2504.16005>); Schneider, Wistuba, Klein, Golebiowski,
  Zappella, Merra, ICML 2025 (<https://www.alphaxiv.org/abs/2412.07820>); built on Jamieson & Talwalkar, arXiv 2015
  (<https://www.alphaxiv.org/abs/1502.07943>) and Li, Jamieson, DeSalvo, Rostamizadeh, Talwalkar, JMLR 2018
  (<https://www.alphaxiv.org/abs/1603.06560>). These discard candidates early; they do not produce a full score vector.

**Benchmark compression and score imputation.**
- Polo, Weber, Choshen, Sun, Xu, Yurochkin, *tinyBenchmarks*, ICML 2024 (<https://www.alphaxiv.org/abs/2402.14992>);
  Vivek, Ethayarajh, Yang, Kiela, *Anchor Points*, EACL 2024 (<https://www.alphaxiv.org/abs/2309.08638>);
  Polo, Xu, Weber, Silva, Bhardwaj, Choshen, de Oliveira, Sun, Yurochkin, *Efficient multi-prompt evaluation of LLMs*,
  NeurIPS 2024 (<https://www.alphaxiv.org/abs/2405.17202>); Li, Ma, Ballesteros, Benajiba, Horwood, *Active Evaluation
  Acquisition for Efficient LLM Benchmarking*, arXiv 2024 (<https://www.alphaxiv.org/abs/2410.05952>); Kossen, Farquhar,
  Gal, Rainforth, *Active Testing*, ICML 2021 (<https://www.alphaxiv.org/abs/2103.05331>); survey: Ling, Lin, Huang, Li,
  Liu, Zhong, Wu, Lin, arXiv, October 2026 (<https://www.alphaxiv.org/abs/2610.18248>). The idea "other systems' item
  outcomes predict this system's" is theirs. The carried map is that idea with earlier *candidates of earlier runs*
  as the other systems.

**Estimation with a predictor and a small audit.**
- Angelopoulos, Bates, Fannjiang, Jordan, Zrnic, *Prediction-Powered Inference*, arXiv 2023
  (<https://www.alphaxiv.org/abs/2301.09633>); Angelopoulos, Duchi, Zrnic, *PPI++*, arXiv 2023
  (<https://www.alphaxiv.org/abs/2311.01453>); Fisch, Maynez, Hofer, Dhingra, Globerson, Cohen, *Stratified PPI*, arXiv
  2024 (<https://www.alphaxiv.org/abs/2406.04291>); Zrnic, Candès, *Active Statistical Inference*, arXiv 2024
  (<https://www.alphaxiv.org/abs/2403.03208>). The paired estimate is this family with the parent's row vector as the
  prediction. **The estimator is not new as statistics.**
- Fitness inheritance in evolutionary computation: Pelikan, Sastry, *Fitness inheritance in the Bayesian optimization
  algorithm*, IlliGAL report, 2004 (<https://www.alphaxiv.org/abs/cs/0402032>). Scoring a child from its parents is an
  old idea there. (The 1995 paper usually credited with it and the F-Race paper could not be opened and are not cited.)

**Selection noise.**
- Hu, Tang, *The Winner's Curse in LLM Self-Improvement Loops: Selection Noise, Lock-in, and Acceptance Rules*, arXiv,
  October 2026. Inflation 13–20 points at 16 examples and 1–5 at 256, GEPA and MIPROv2 included; alternative
  acceptance rules do not beat greedy. **This already contains the core of §3.4;** my replays agree with it.
  <https://www.alphaxiv.org/abs/2610.09239>
- Lumer, Sen, Subbiah, Paul, arXiv, October 2026 (<https://www.alphaxiv.org/abs/2610.12601>); Cawley, Talbot, JMLR 11,
  2010 (<https://www.jmlr.org/papers/v11/cawley10a.html>); Dwork, Feldman, Hardt, Pitassi, Reingold, Roth, arXiv 2015
  (<https://www.alphaxiv.org/abs/1506.02629>); Miller, *Adding Error Bars to Evals*, arXiv 2024
  (<https://www.alphaxiv.org/abs/2411.00640>).

**Item-level views and minibatch composition.**
- Swayamdipta, Schwartz, Lourie, Wang, Hajishirzi, Smith, Choi, *Dataset Cartography*, EMNLP 2020 — the ancestor of
  any "map" of items by outcome dynamics (<https://www.alphaxiv.org/abs/2009.10795>); Rodriguez, Barrow, Hoyle, Lalor,
  Jia, Boyd-Graber, ACL-IJCNLP 2021 (<https://aclanthology.org/2021.acl-long.346/>); Northcutt, Athalye, Mueller,
  NeurIPS 2021 Datasets and Benchmarks (<https://www.alphaxiv.org/abs/2103.14749>); Vendrow, Vendrow, Beery, Madry,
  arXiv 2025 (<https://www.alphaxiv.org/abs/2502.03461>).
- Mitra, Mahmud, *Beyond Aggregate Accuracy: Item-Level Transitions in Prompt Optimization*, arXiv, October 2026:
  churn is ≥ 5× the net change in 5 of 9 settings (<https://www.alphaxiv.org/abs/2610.19084>). Chen, Wang, Chen,
  *AdaGEPA*, arXiv, September 2026: an adaptive reflection sampler (<https://www.alphaxiv.org/abs/2609.39927>).
  Arutchev, Jiang, *The Effects of Minibatches on Automatic Prompt Optimization*, NeurIPS 2026 workshop
  (<https://neurips.cc/virtual/2026/169819>): larger minibatches raise the share of accepted revisions that hold on
  validation (63.5 % → 90.0 %) without a stable gain in final accuracy. Giummarra, Baglieri, Di Maria, Farruggio,
  Piatto, Micale, arXiv, October 2026 (<https://www.alphaxiv.org/abs/2610.26020>): no optimizer improved HotpotQA
  there. GEPA itself: Agrawal et al., ICLR 2026 (<https://www.alphaxiv.org/abs/2507.19457>); MIPROv2: Opsahl-Ong,
  Ryan, Purtell, Broman, Potts, Zaharia, Khattab, EMNLP 2024 (<https://www.alphaxiv.org/abs/2406.11695>).

**What is new, stated honestly.**

| Element | New? |
|---|---|
| Reading fewer validation rows, chosen by informativeness, inside one run | No (IPOMP, SESS, POES) |
| Avoiding full validation in reflective optimization | No (Zhou & Cheng) |
| Imputing unread scores from other systems | No (tinyBenchmarks, AEA, PromptEval) |
| Difference estimator with an audit | No as statistics (PPI family); scoring a child as parent plus measured difference inside prompt evolution: not found |
| Winner's curse of the returned prompt; no better acceptance rule | No (Hu & Tang) |
| Detecting bad items from failures | No (Northcutt; Vendrow) |
| **Item structure carried across optimization runs as a reusable object** (planning the first proposal of a new run) | **Not found** |
| **Rows dead for one optimizer are dead for other optimizers and for inference-time restructuring** | **Not found** |
| **Repair rate of a shown failure by carried item class (5 % / 29 % / 44 %)** | **Not found**; AdaGEPA and Arutchev & Jiang are adjacent |
| **Rerun-variance accounting by item class** | Not found; follows from standard variance arithmetic |

The paper that this supports is an empirical one about transfer of item structure, with a small method attached, not
a new estimator.

---

## 6. Minimal evidence plan

Prices: GLM 5.3 Flash on wafer/us, $0.042 / M input, $0.184 / M output. G3 cost $7.23 for 4 runs, about $1.8 per GEPA
run with its DEV reads [P, task brief]; assuming about 7,000 metric calls per run this is **≈ $0.00026 per call** [E]. One seed per arm, GLM
only, ≤ 48 workers, each step a small orx node. Key balance ≈ $139.

| Step | What | Runs | Cost [E] | Decision rule, fixed now |
|---|---|---|---|---|
| **P0** | Records and code: correct the three record errors (§7); land `taskmap` behind a flag; fix defects 8–9; build the HotpotQA and HoVer maps from saved states (wafer/us G3 runs first, older runs as prior) | none | $0 | — |
| **P1** | Randomised repair test. From saved parents of G3 plain runs, build minibatches of 3 training rows whose parent failures are (a) all dead, (b) ≥ 1 hard, by coin flip; run reflection + child on the minibatch only. 200 proposals per arm per task, HotpotQA and HoVer | 800 proposals × (6 rollouts + 1 reflection) | **≈ $2** | Supported if repair(hard) ≥ 2 × repair(dead) with the 95 % interval of the ratio above 1 on both tasks, and repair(dead) ≤ 10 %. If repair(dead) > 15 % on either task, drop the proposer consumer |
| **P2** | Second-run test. GEPA on HotpotQA and HoVer with the carried map (plan from the first proposal, paired JS estimate, imputed vectors in the front, fixability sampler on), same metric-call budget as the saved G3 plain arms, which are reused as the baseline. Then every candidate of the 2 new and 2 baseline runs on DEV300 (≈ 4 × 20 × 300 calls) | 2 GEPA runs + 24,000 DEV calls | **≈ $3.6 + $6.2 ≈ $10** | (i) Cost: validated candidates per 1,000 metric calls ≥ 1.6 × baseline on both tasks. (ii) Estimation: rmse of the estimate against a full read of 8 random candidates per run ≤ 2.0 pp (cost included). (iii) Search unchanged in kind: share of iterations whose parent is the seed ≤ baseline + 10 pp. (iv) Non-inferiority: paired-by-item DEV difference of the returned programs, lower 95 % bound ≥ −3 pp. All four on both tasks = pass; (i) or (ii) failing = stop the evaluator consumer |
| **P3** | Only if P2 passes: the same on IFBench and LiveBench with the Qwen-free GLM maps | 2 runs + DEV | ≈ $8 | same rules; a third and fourth task make the claim "across tasks" |
| **P4** | Only if P1–P3 pass: one task with a different optimizer (MIPROv2 full evaluations planned by the same carried map) | 1 run + DEV | ≈ $4 | rule (ii) only; shows the map is the task's, not GEPA's |

Total to a decision: **P0–P2 ≈ $12–13**. To a paper-grade claim across four tasks and two optimizers: ≈ $25.

Why the DEV matrices: with one seed and 300 DEV rows a difference under about 5 pp between two returned programs is
not resolvable (se 2.4–2.8 pp each). A full candidate × DEV matrix turns one run into ~20 paired observations of
"estimate against held-out score" and is the only cheap way to say anything about selection quality.

What P2 cannot show with one seed: that the final program is better. It can show that the run was cheaper, that the
estimates were accurate, and that the search was not distorted. That is the claim to make.

---

## 7. What not to claim, and what is wrong in the current records

**Do not claim**

1. That the map "removes the winner's curse" in MIPROv2. A constant does the same; it is shrinkage to the incumbent.
2. That the map arm of G3 ran "the same search at 46 % of the validation cost". Parent selection changed.
3. That 1.685 was a substantive miss, or that 1.79 was a substantive pass. Both follow from warm-up arithmetic.
4. Any DEV improvement from G3 or G4u. Every difference is inside one standard error.
5. "Returned program in the real top 3" as evidence. It is true by construction.
6. That the library policy is accurate in general. Pooled over 67 runs it is worse than a raw random subset until
   the audit shift is added.
7. That item classes transfer across task models. They transfer across runs and optimizers; across models only
   weakly (0.67 / 0.39).
8. Early stopping or a safer return rule from the map. Both lose on replay.
9. That 88 % of never-solved items are defective, as a rate. It is 22 of 25 rows of one benchmark, by my reading
   without predictions.
10. That steering the reflection minibatch improves final accuracy. Only the repair-rate split is measured, and it is
    observational.
11. Statistical guarantees from the proposed estimator's interval. It under-covers.
12. Novelty for subset selection, score imputation, winner's-curse measurement or label-error detection.

**Wrong or misleading in the current records**

| File | What it says | What the logs say |
|---|---|---|
| `docs/SCREENS.md` (G4u-r, line 559) | "one minibatch raised and scored 0.0" in the HotpotQA plain rerun | the last **full** evaluation (300 rows) raised; plain has 12 valid full evaluations, map 13 |
| `docs/SCREENS.md` (G3) | HoVer audit rmse over 10 candidates | 9 candidates; candidate 2 was read in full |
| `docs/SCREENS.md` (G4u rule) | mechanism confirmed by MAE ≤ 0.75 × plain | the rule is passed by a constant predictor; it does not test the map |
| `README.md`, `docs/GLITCHMAP2.md` | GEPA: same result at 46 % of validation rows; MIPROv2: the map fixes the minibatch objective | overstated for the reasons in §1.1 and §1.2 |
| `docs/GLITCHMAP2.md`, `failmap.py` docstring | excess audit flips trigger a full read | `audit_flips` is never used |
| `docs/RETHINK-FABLE-20261203.md` (my earlier analysis) | predicted map rmse 1.33 vs random 2.65 at 46 % of rows | correct for those 20 runs; "random" there was random rows with parent imputation, not a raw subset mean (about 2.7), and the result does not hold on the 67-run population (4.31) |

---

## Appendix: files of this analysis

- Replays: `docs/fable-20261204/replays/` — `v1_g3_verify.py`, `v2_g4u_verify.py`, `e1_estimators.py`,
  `e1b_per_run.py`, `e3_budget_curve.py`, `e4_cross_run_items.py`, `e5_honest_progress.py`, `e7_return_rules.py`,
  `e8_frontier_bridge.py`, `e9_reflection_minibatch.py`, `e10_noise_by_class.py`, `e11_portable_map.py`,
  `e13_taskmap_module_check.py`; helpers `fmlib.py`, `harness.py`, `peek_results.py`.
- Outputs: `docs/fable-20261204/out/` (one `.txt` per script; `e12_validation_share.txt` from an inline computation;
  `e1_estimators_quick.txt` is the 4-draw run).
- Proposed code: `docs/fable-20261204/proposed/taskmap.py`, `test_taskmap.py`.
- Server scratch (read-only extraction, no process touched): `/root/glitchmap-fable-20261204/`.
