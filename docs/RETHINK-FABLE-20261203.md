# GLITCHMAP rethink — where failure knowledge can still beat plain GEPA (Fable 5.2, 2026-12-03)

No model call was made for this document. Every number marked **measured** comes from a replay on saved outputs
(scripts and outputs in `docs/rethink-replays/`, index in Appendix A); everything marked **est.** is arithmetic on
those numbers and is what the screens of section 6 are for. Data: the GLM stand (2026-11-30) and the Luna stand
(2026-12-02) whole runs, PS0–PS5, the exact replication of the GEPA team's pipeline (all read from the research
server, read-only, on 2026-12-03 and stored under `docs/rethink-replays/data/`), the local taxonomies and traces in
`results/`, and MORPHEN's DEV rows.

---------------------------------------------------------------------------------------------------------------------

## 0. Verdict

1. **A large accuracy win at equal dollars is not available to any implementation on HotpotQA / IFBench / HoVer with
   GLM.** Three measured facts bound it: (i) the second half of GEPA's budget adds only +1.40 pp [+0.73, +2.33] on
   validation (20 runs; selection-optimistic), so even a search twice as efficient gains about that much; (ii) what the
   reflection LM is shown explains almost none of the real spread between proposals (HotpotQA: minibatch 1.6 pp sd
   against 5.1 pp for re-sampling the reflection on the same traces; IFBench: real spread 0.8 pp in all), so failure
   knowledge cannot make proposals better through data either, only through selection; (iii) honest selection has a
   ceiling too (best of 12–20 siblings on a 30-row probe: +2.9 pp per step on HotpotQA, nothing on IFBench).
2. **A real, measurable advantage does exist, and it is in a different place: search control.** 94 % of a GEPA run's
   metric calls are full validations, and the three decisions that spend them are made blind to how the program
   fails: which rows a child is read on, which gate passes are believed, which per-item "wins" are believed.
   An item-level *failure map* (dead / contested / unanimous rows, stable vs flaky failures), built for free from the
   candidates × rows matrix GEPA already holds, changes all three:
   - reading 46 % of the rows chosen by the map reproduces a candidate's full-validation score to 1.33 pp
     (random rows at equal cost: 2.65 pp) and returns a candidate from the real top 3 in 95 % of replays (random: 80 %)
     — the full validation's own test–retest sd is 2.15 pp;
   - a child identical to its parent passes GEPA's minibatch gate 28 % of the time on HotpotQA and 51 % on IFBench
     (observed pass rates of real proposals: 42 % and 48 %); requiring the failure to be *stable* cuts the null rate
     to 10 % / 32 %, while a larger minibatch does not (29 % / 50 % at size 5);
   - a row the parent alone solves is kept by its child 27 % of the time: GEPA's per-item Pareto front is mostly
     recording lucky samples.
   **Est.** effect of the three together: plain GEPA's result for roughly 40–55 % of the metric calls, or about
   +1.5..+2.5 pp on validation (half of that on DEV) at equal small budgets on HotpotQA / HoVer, about 0 on IFBench.
   That is "GEPA + failure knowledge beats plain GEPA at equal dollars" in the anytime sense, of moderate size.
3. **Diagnosis as text for the reflection LM stays dead, and so do two of the proposed directions:** mode-conditioned
   diversity (a mode-conditioned proposal is exactly as different from plain as a second plain sample: 15.5 % vs
   15.4 % of items scored differently) and minibatch choice by failure mode (no dependence of gain on the minibatch's
   failures within a parent). Inference-time routing by certified modes cannot reach the recall the agreement cascade
   already has.
4. **Recommendation.** Rebuild GLITCHMAP as *GLITCHMAP 2: a failure map that drives GEPA's own extension points*
   (`val_evaluation_policy`, `acceptance_criterion`, `batch_sampler`, `candidate_selection_strategy`,
   `stop_callbacks` — all present in the pinned gepa main), keep the certified taxonomy as the report layer, and drop
   the enricher from the default path. Two screens decide it for about $6.3 of new spend (plus two plain GEPA anchors,
   $4.4, that RIDER-4D's S4 needs anyway); an optional integration check adds $3.3; $14.0 in all. If both screens
   fail, the honest outcome is a diagnostic tool plus the negative result already on file.

---------------------------------------------------------------------------------------------------------------------

## 1. What our own runs say about GLITCHMAP 1.x (R2)

### 1.1 Why it acted on 5/47, 2/35, 0/47 (GLM) and 4/37, 3/17, 0/50 (Luna) mutations

| cause | measured |
|---|---|
| one failed run per decision | 62–72 % of HotpotQA mutations had exactly 1 judged (failed) run; IFBench 68–94 %. A plan needs a certified mode to fire on that one run, in the component that round-robin happens to be rewriting (`planner.py` drops findings whose component is not in `components_to_update`) |
| the taxonomy describes the seed program | modes were induced and certified on 200 base-program traces. The dominant certified HotpotQA mode (verbose answer; 35–40 % of base failures) is what GEPA's first accepted candidates remove: of the base program's "verbose" failures the final best program solves 62 %, of "yes/no answered with a sentence" 97 % (signature table, 1.5). Later parents fail in other ways that were never certified |
| certification can only pass very frequent modes | 1.3 |
| nothing certified → the judge is never called | HoVer frozen arms: 0 judged runs in 47 and 50 mutations (`Config.judge_only_certified`) |
| the "do nothing" arm | not the cause: a certified mode starts at Beta(2,1) against Beta(1,1); it wins the draw most of the time |

Coverage was never the binding constraint: with provisional modes allowed and the judge on every failure (PS4,
`glitchmap_wide`) GLITCHMAP acted on 47 of 48 mutations and the children were −0.53 pp [−2.34, +1.67] against plain.
Raising coverage of the reflection path buys nothing; the path itself is null.

### 1.2 What the judge was shown

`integrations/gepa.py` builds the judged "final output" as `_text(pred, 20000)` cut at 3000 characters
(`trajectory_to_trace`: `output=...[:3000]`), i.e. **every** prediction field, not the scored one.

| | measured on the 200 traces per benchmark |
|---|---|
| HotpotQA | `output` = the answer followed by the retrieved documents in 100 % of runs; cut at the cap in 99 %; a step input cut at 3000 in 76 % |
| HoVer | `output` = the document dump; cut at the cap in 100 %; step inputs cut in 82 % |
| consequence | modes that describe the rendering: GLM HotpotQA M.3 "auxiliary fields appended to answer" fires on 56/57 failed and 63/63 passed runs with κ = 1.0; Luna HotpotQA M.2 "leaks retrieval traces into the answer" 49/57 and 60/63; `SYS.truncated` 49/57 and 57/63 (HotpotQA), 63/67 and 49/53 (HoVer). The lift test removed them, as designed — but two of four induced HotpotQA modes and the only firing signal were spent on an artifact, and on HoVer the annotators were asked to judge retrieval from a truncated dump (κ lower bounds 0.07–0.31) |

### 1.3 Why almost nothing was certified, and why online candidates never stayed certified

Simulation with glitchmap's own `stats.py` (3 annotators, each recognising a true instance with probability 0.85 or
0.75 and firing falsely on 2 % of other runs; gates: κ lower bound ≥ 0.40, lift lower bound > 0, support ≥ 2).
Probability that a **real** mode is certified, by its prevalence among failures:

| certification set | annotator sensitivity | 5 % | 10 % | 20 % | 35 % |
|---|---|---|---|---|---|
| offline, 57 failed / 63 passed | 0.85 | 1 % | 12 % | 56 % | 94 % |
| | 0.75 | 0 % | 2 % | 23 % | 60 % |
| online window of 60 runs (≈ 20 failed) | 0.85 | 0 % | 1 % | 12 % | 45 % |
| | 0.75 | 0 % | 0 % | 3 % | 13 % |
| online window of 45 runs (≈ 12 failed) | 0.85 | 0 % | 4 % | 6 % | 28 % |

The gates are not too strict in principle; the samples are too small for them. Offline, only a mode covering a third
of all failures passes reliably — exactly the modes a reflection LM meets in its first minibatches. Online, a window
of 45–60 minibatch runs cannot certify anything rarer than about half of the failures, which is what the lineage shows:
M.5 "incomplete full-name answer", M.6 (HotpotQA) and M.2 "minimum sentence count" (IFBench) were found, relevant, and
ended provisional; each recertification also demoted the certified modes (kept only by the "no contrary evidence"
rule), and cost 3 annotators × 60 runs × 2 rounds ($0.68 of judge spend against $0.04 for the frozen arm).

### 1.4 Why the causal check never concluded

`causal.py` needs `min_targeted = 3` targeted items; a minibatch has 3 items and usually one failure. **All 25
targeted mutations of all whole runs ended "inconclusive"** (the only "fixed" verdicts are for plain plans). The fix
posterior θ was therefore driven by `success()`'s point estimate on one item, i.e. by the same re-roll noise as GEPA's
gate (section 2.2). The check is structurally unable to work at the minibatch; the place where paired evidence exists
is the child's full validation (300 rows against its parent), which GLITCHMAP never read.

### 1.5 The metric already names the failure, for free and with κ = 1

Deterministic signatures computed from the metric's own feedback and the scored field (no model call), on the base
program's failures, with their fate in six saved GEPA runs on the same validation rows:

| HotpotQA signature (88 failures) | share | best program solves | no candidate ever solves |
|---|---|---|---|
| verbose: gold span inside a longer answer | 44 % | 62 % | 27 % |
| gold never retrieved | 23 % | 21 % | 69 % |
| gold retrieved but lost before the final step | 19 % | 16 % | 59 % |
| yes/no question answered with a sentence | 8 % | 97 % | 0 % |
| answer is a fragment of the gold span | 3 % | 0 % | 83 % |

| HoVer (105 failures) | share | best solves | nobody solves | | IFBench (44 failures) | share | best solves | nobody solves |
|---|---|---|---|---|---|---|---|---|
| missed 1 gold document | 75 % | 44 % | 25 % | | repeat the request verbatim | 61 % | 25 % | 46 % |
| missed 2+ gold documents | 22 % | 33 % | 40 % | | the same, model refused | 18 % | 62 % | 29 % |
| a hop query is not a query ("None") | 3 % | 0 % | 33 % | | sentence count | 9 % | 47 % | 7 % |

These cover 100 % of failures (certified LLM modes: 0 % on HoVer, 16–63 % elsewhere, and 91 % only for Luna's broad
IFBench mode, which also fires on 42 % of passing runs), cost nothing, need no annotators, and
separate what instruction search fixes (answer format: 52 % of HotpotQA failures) from what it does not (retrieval and
summarisation: 42 %, mostly never solved by any candidate). The LLM modes were paraphrases of the same facts —
which is also why naming them to a reflection LM that already reads the metric's feedback added nothing.

### 1.6 The exact replication

Their pipeline, GLM everywhere, seed 1: GEPA val 70.6 / test 65.7, GEPA + AdaMAST val 68.8 / test 61.8. The AdaMAST
arm paid 4 % of its dollars to the judge and validated 18 candidates against 20. In both arms the accepted children
changed validation by +0.55 pp [−0.16, +1.26] against their parents and 42 % of them were worse than the parent; the
validation-to-test drop was 4.9 and 7.0 pp. One pair of runs with that much selection noise cannot rank the arms; the
mutation-level screens (−1.28 pp per mutation for the enricher, null −0.11) remain the evidence that carries weight.

---------------------------------------------------------------------------------------------------------------------

## 2. Where a GEPA run's money and noise are (R1, R3, R3b, R6)

### 2.1 Budget (20 complete runs, 121,418 metric calls)

| | measured |
|---|---|
| full validations | 93.9 % of all calls; proposals (parent and child on the minibatch, skipped minibatches included) 6.1 % |
| gate | 914 proposals, 360 accepted (39 %); 502 of 1,416 iterations skipped on a perfect minibatch |
| accepted children against their own parent, full validation | +2.22 pp [+1.80, +2.64]; 71 % better, 27 % worse; children of the seed +4.97, of any other parent +1.48 (HotpotQA +1.21, 59 % better) |
| became the leader / on the final best's ancestry | 27 % / 20 % of accepted children |
| calls spent validating children not better than their parent | 26.2 % of all calls |
| budget when the final best was found | median 74 % (quartiles 58 / 87 %) |
| best validation over the seed at 25 / 50 / 75 / 100 % of the budget | +10.4 / +12.4 / +13.2 / +13.8 pp; second half +1.40 [+0.73, +2.33] (HotpotQA +1.56, HoVer +1.89, IFBench +0.91) |

### 2.2 Noise (the same saved candidate evaluated 2–5 times on the same 60 rows; 19 HotpotQA and 12 IFBench candidates)

| | HotpotQA | IFBench |
|---|---|---|
| a row imperfect in one evaluation scores higher in the next | 26.3 % | 52.0 % |
| a row perfect in one evaluation scores lower in the next | 10.2 % | 4.3 % |
| sd of the difference between two evaluations of one program, 60 rows (→ 300 rows) | 4.81 pp (2.15) | 3.56 pp (1.59) |
| minibatch gate passed by a child identical to its parent (size 3) | 28 % (1 / 2 / 3 failed items: 21 / 42 / 61 %) | 51 % |
| observed pass rate of real proposals in the whole runs | 42 % (32 / 70 / 50 %) | 48 % |
| null pass rate with minibatch size 5 | 29 % | 50 % |
| null pass rate when the failed items must fail again in one more parent run | 10 % | 32 % |

Reading: on HotpotQA about half of the gate passes are what a re-roll of the parent would also produce (two-point
mixture on the single-failure case: 16 % of proposals really fix their item, 56 % of passes are re-rolls); on IFBench
the gate is statistically indistinguishable from re-rolling. Each pass buys a 300-row validation. A larger minibatch
does not help; knowing that the failure is stable does. (HoVer has no repeated evaluations on file.)

### 2.3 The per-item front (320 accepted children with ≥ 3 earlier candidates)

| validation rows, by what the pool knew before the child | share of rows | child's score differs from its parent's |
|---|---|---|
| contested fail: the parent fails, an earlier candidate solves | 17.4 % | 45.5 % |
| contested pass: the parent solves, an earlier candidate fails | 25.6 % | 19.5 % |
| dead fail: the parent fails, nobody has solved it | 17.7 % | 9.0 % (HotpotQA 2.7 %) |
| unanimous pass | 39.3 % | 2.1 % |

| the parent solves a row and … of the earlier candidates solve it too | 0 % (unique) | 1–25 % | 26–75 % | 76–99 % | 100 % |
|---|---|---|---|---|---|
| the child keeps the solve | 27 % | 44 % | 75 % | 92 % | 98 % |
| the parent fails the row; the child improves it | 7 % | 20 % | 49 % | 74 % | 87 % |

Reading: a row's outcome for a new child is predicted by the pool's solve rate on that row far better than by the
parent's own stored outcome. Unique wins — what the instance-level Pareto front rewards — are kept 27 % of the time.
57 % of the rows (dead and unanimous) carry almost no information about a new child. By benchmark, the final best
program's failures are "dead in the pool" to 68 % (HotpotQA), 38 % (HoVer), 32 % (IFBench).

### 2.4 Proposals (648 HotpotQA and 408 IFBench children of PS0–PS4; evaluation noise removed with 2.2)

| variance of a child's 60-row score, pp² | total | noise | parent | minibatch (examples and component) given parent | reflection sample given minibatch |
|---|---|---|---|---|---|
| HotpotQA, all screens | 63.6 | 11.6 | 23.1 | 2.7 | 26.2 |
| HotpotQA, GLM reflection (PS3–PS4) | 67.9 | 11.6 | 28.1 | −0.7 | 29.0 |
| IFBench, all screens | 7.3 | 6.3 | 0.6 | 0.7 | −0.3 |

Real spread between proposals of one parent: 5.4 pp sd on HotpotQA, of which the minibatch contributes 1.6 pp and
re-sampling the reflection on the very same traces 5.1 pp; 0.8 pp on IFBench. Within a parent, the mean gain of a
mutation does not depend on how many failures its minibatch contained (HotpotQA 1 / 2 / 3 failures: −0.05 / +0.07 /
+0.20 pp around the parent's mean, all intervals through zero).

---------------------------------------------------------------------------------------------------------------------

## 3. Directions inside the GEPA loop, ranked

| rank | direction | verdict | what decides it |
|---|---|---|---|
| 1 | (c) selection, acceptance and what gets validated — through an item-level failure map | **real, moderate; the only lever on the 94 %** | measured replays R5, R7, R3b; screens G2, G3 |
| 2 | (e) other search control: denoised parent selection, stop on exhausted fixable mass | plausible, small, free to add once the map exists | descriptive replays R6; rides on G4 |
| 3 | (d) data lever: which training items to reflect on | weak; one cheap variant survives (prefer items some candidate solves) | R4-D, R6.1 |
| 4 | (a) mode-conditioned diversity + best-of-k | **not supported**: plain re-sampling is as diverse | R4-B, R4-C |
| — | (b) inference-time routing (secondary) | not competitive with the agreement cascade at the recall certified modes have | R8 |

### 3.1 (c) Selection and acceptance with a failure map — rank 1

**Mechanism.** GLITCHMAP keeps, per validation row, the scores of all candidates read so far (the matrix GEPA already
stores) and derives: the pool's solve rate, its variance, the class (dead / contested / unanimous), and — from the few
rollouts spent on confirmation — which failures are stable. Three uses:

- **c1. Map-ordered sparse validation.** A new child is read on the rows where earlier candidates disagree plus a
  random audit of the rest; unread rows are imputed from its parent; the stratified estimate replaces the full mean;
  a child whose audit rows flip more than the null rate allows is read in full.
- **c2. Stable-failure gate.** Before a proposal is believed, the parent's failed minibatch items are run once more;
  if they pass, the minibatch is discarded as flaky (cost: 1–2 rollouts). The acceptance threshold is the measured null
  pass rate, not "sum strictly higher".
- **c3. Finalists re-read on contested rows** (the rows saved by c1 pay for it), so that the returned program is not
  the luckiest of twenty.

**Why it can work where feedback failed.** It does not ask the reflection LM to do anything. It moves rows from
places where nothing can change (57 % of rows) and from re-rolls (about half of the gate passes) to candidates that
carry information. The plain alternatives at equal cost are worse in the replays: random rows instead of map rows, a
larger minibatch instead of a confirmation.

**Measured (replays, trajectory held fixed).**

| c1: policy over 20 whole runs, first 3 candidates in full, causal and self-consistent (R7) | rows read per later candidate | rmse of the estimated validation mean | corr. with the real mean | returned candidate in the real top 3 | regret |
|---|---|---|---|---|---|
| map: top 40 % by pool disagreement + 10 % audit | 46 % | 1.33 pp (HotpotQA 1.47, HoVer 1.80, IFBench 0.87) | 0.952 | 94.8 % | 0.40 pp |
| random rows, same number, same imputation | 46 % | 2.65 pp | 0.784 | 79.5 % | 0.95 pp |
| map: top 25 % + 10 % audit | 32 % | 1.84 pp | 0.918 | 92.2 % | 0.54 pp |
| map: top 50 % + 10 % audit | 55 % | 1.08 pp | 0.963 | 95.2 % | 0.27 pp |

- Reading order alone (R5): the first third of the rows in pool-disagreement order holds 74 % of all child-vs-parent
  change (random order: 33 %); after half of the rows the final paired change is known to 1.12 pp (random: 2.35 pp).
- Against a *fresh* evaluation of the same programs (R7b, 16 HotpotQA candidates, rows 0–59): full validation 4.23 pp
  rmse, map-sparse 4.77 pp, random-sparse 5.54 pp — the unread rows carried about a tenth of the information.
- What does **not** pay: an early stop against the child's own parent saves only 9–11 % of rows even in map order
  (32 % of accepted children are not better than their parent, most of them by little); and for ranking *ungated*
  siblings, map rows are no better than random rows (corr. with held-out gain 0.22 vs 0.22 at 10 rows) because the
  spread there is dominated by broken children that fail everywhere. The saving comes from not reading dull rows, for
  candidates that already passed a gate.
- c2 (R3b, R6.1): null pass rate 28 % → 10 % (HotpotQA), 51 % → 32 % (IFBench) with confirmation; 33 % / 54 % of
  minibatches are discarded as flaky. In the whole runs, proposals whose failed training item was never solved
  elsewhere in the run passed the gate 17 % of the time, the others 42 %.

**Est. (to be replaced by G2 / G3).** HotpotQA arithmetic with the measured rates: plain GEPA spends about 134 calls
per proposal and validates 21 children per run, about 10 of them real fixers; with c1 + c2 a proposal costs about 48
calls, so the same budget screens about 136 proposals and validates about 38 children, about 27 of them real fixers.
On the measured budget curve (about +1.7 pp of validation per doubling on HotpotQA, more on HoVer, 0.8 on IFBench)
that is +1.5..+2.5 pp of validation at the full budget and more at 25–35 % budgets, or the same result for 40–55 % of
the calls. DEV gains will be smaller than validation gains (winner's curse; c3 exists to limit it).

**Smallest decisive screens.** G2 (gate) and G3 (evaluation policy), section 6.

**Risk.** (i) Imputed rows accumulate along a lineage — the audit and the "read in full on excess flips" rule are
there for it; G3 measures the error by completing the finalists. (ii) The replays hold the trajectory fixed; in a
closed loop the estimated scores steer the front. The front is already mostly noise (2.3), so the added error should
matter little, but only a run can show it. (iii) On tasks with 45–50 validation rows there is nothing to save.
(iv) Fractional metrics (IFBench) have more movement on "dead" rows (23 % differ): the variance ordering handles it,
the four-class map does not.

### 3.2 (e) Other search control — rank 2

- **Denoised parent selection.** Measured: unique wins are kept 27 % of the time, wins shared with ≤ 25 % of the pool
  44 % (2.3); children of the current leader gain less than children of other parents (+1.67 vs +2.36 pp, 59 % vs
  73 % better), as expected when the leader is partly a lucky draw. Mechanism: a `CandidateSelector` that counts a
  row for a candidate only when the win was confirmed or is shared, i.e. Pareto on shrunk row scores. Plain
  alternative: GEPA's selector. No free replay can value it (the trajectory changes); it rides on G4 as a switch.
- **Stop on exhausted fixable mass.** Measured: a quarter of the budget reaches +10.4 of the final +13.8 pp; the best
  program's remaining failures are dead in the pool to 68 % on HotpotQA; signatures say which kinds are never fixed
  (1.5). Mechanism: a `stop_callbacks` rule that ends the search when the leader's contested-fail mass times the
  measured fix rate falls under the minimum worthwhile gain. Value: returned dollars, not accuracy. **Est.** 15–30 %
  of the budget on saturated tasks. Decision inside G4's trace (would it have stopped before the last improvement?).
- A caution for RIDER-4D's S0.2 (35 of 41 final bests descend from a non-leader): with a test–retest sd of 2.15 pp
  on 300 rows, "the leader" is often not the best program, so part of that statistic is noise, not evidence for the
  per-item front.

### 3.3 (d) Data lever — rank 3

Measured against it: minibatch content explains 2.7 of 29 pp² of the real within-parent variance on HotpotQA and the
gain does not grow with the number of failures shown (2.4); earlier examples of the planned mode were no better than
random earlier failures (PS1). One cheap variant has support: a training item that some other program solved leads
to a gate pass in 42 % of single-failure proposals and to children at +2.37 pp [+0.95, +3.79] (77 % better than the
parent); an item never solved elsewhere passes in 17 % (R6.1). A `BatchSampler` that prefers contested training items
and skips known-dead ones raises yield per proposal; since proposals are 6 % of the budget the dollar effect is small.
It is included in G4, not screened on its own.

### 3.4 (a) Mode-conditioned diversity and best-of-k — not supported

Measured (R4-B, same parent, same minibatch, mutations where the enricher acted): a GLITCHMAP-conditioned child
scores 15.5 % of items differently from the plain child; a second plain child 15.4 % (HotpotQA, n 88; IFBench 8.3 %
vs 7.9 %, n 75); instruction word distance 0.63 vs 0.61; honest best-of-2 (choose on one half of the rows, read on
the other): (plain, mode-conditioned) minus (plain, plain_b) = −0.42 pp [−1.15, +0.31] on HotpotQA, +0.30
[−0.15, +0.74] on IFBench. Conditioning on a mode adds no diversity that re-sampling does not give for free.

Plain best-of-k itself (R4-C, HotpotQA, 30-row probe, held-out): k = 1: +0.24 pp; k = 3 from one minibatch +1.20;
k = 3 from different minibatches +2.17 [+0.66, +3.86]; all 12–20 children of a parent +2.94 [+1.02, +4.95]; a
6-row probe already gives +1.95. IFBench: +1.04 → +1.43, nothing to select. GEPA's cheap gate is already a
sequential best-of-k; the improvement available is the gate's noise control (c2), not modes.

### 3.5 (b) Inference-time routing — secondary, not competitive

Bar measured on MORPHEN's DEV rows (GEPA cells, R8): "run the reviewer only when a second, differently optimized
program disagrees" (one extra cheap call) already has 85–97 % recall on the program's failures on AIME, ToolHop,
NATURAL PLAN and 49–78 % on HotpotQA, BIRD, LiveBench, and matches or beats the always-on reviewer on HotpotQA
(79.3 vs 78.3 with the reviewer on 17 % of items), ToolHop (60.0 vs 54.0) and NATURAL PLAN (90.5 vs 87.5). A
certified-mode detector with the best coverage on file at a low false-fire rate (63 % of failures) and *no* false
flags at all would reach 78.8 on
HotpotQA, 77.7 on AIME (cascade 86.0), 86.5 on NATURAL PLAN (cascade 90.5). A perfect failure detector would add
+1.4 (HotpotQA) to +9.3 pp (GPQA) over the cascade, so the headroom is real, but it needs ≥ 85–95 % recall with few
false flags, which is a correctness predictor, not a failure taxonomy (and an LLM judge for that job was already
refuted in MORPHEN: +0.77 pp for $46.9). No screen proposed.

---------------------------------------------------------------------------------------------------------------------

## 4. The redesign: GLITCHMAP 2

**One sentence.** GLITCHMAP 2 turns what a search already knows about where its program fails — which rows are dead,
contested or flaky, and which failure signatures are ever fixed — into GEPA's row-spending decisions; the reflection
prompt is left alone.

### 4.1 Keep / change / drop / add

| | item | where |
|---|---|---|
| keep | certification of deterministic modes by lift and support; versioned lineage; cost meter; evidence verification | `certify.py` (signal branch of `Certifier.measure`), `taxonomy.py`, `llm.py`, `judge.verify_evidence` |
| keep | the proposal screen as the instrument (null −0.11 over 228 pairs) | `experiments/screens/ps.py` |
| keep, demote | the LLM-induced taxonomy: a report for the user (what fails, what is never fixed), off the optimization path | `induce.py`, `judge.py`, CLI `show` |
| change | **the scored output.** `segment_dspy_batch` / `trajectory_to_trace` must pass the metric's field(s) as `output` and the other prediction fields as steps; no 3000-character cut of the scored field; signals run on the scored field | `integrations/gepa.py` lines building `rec["output"]` and `Trace(output=...[:3000])`; `signals.detect` |
| change | **modes as executable predicates.** A mode is a predicate over (scored output, gold, metric feedback, step outputs), proposed by the LLM from contrast pairs or written per metric, executed on every saved row; κ is 1 by construction, so certification needs lift and support only and works on thousands of rows instead of 120 | new `signatures.py` next to `signals.py`; `induce.py` gets `induce_predicates()` (reject what does not execute); `FailureMode.check` holds the predicate |
| change | **fixability instead of the minibatch causal check.** Per signature: of the rows where it fired on a parent, the share a later candidate solved (the pool matrix), pooled over all accepted children — hundreds of paired rows instead of ≤ 3 items | replaces `causal.causal_check` at the minibatch; `ModeStats.fix_successes / fix_failures` filled from the matrix; `CausalConfig.min_targeted` no longer gates anything |
| change | **online = counting, not annotating.** Signatures are recomputed on every row read; a signature is active while its lift interval on the rows read so far excludes zero. No annotator rounds, no window | `engine.observe` / `recertify`; `GlitchmapEnricher.certify_every`, `certify_window` go away |
| change | **the planner plans rows, not prompts**: which rows a child is read on, which training items are worth a reflection, when the fixable mass is spent | `planner.py` (`Planner.plan` → `plan_rows`, `plan_minibatch`, `should_stop`) |
| drop | reflective-dataset enrichment as the default; the Thompson "plain arm"; component targeting; the evidence bank; κ-gated LLM modes as a precondition for acting | `GlitchmapEnricher.__call__` stays as an off-by-default arm for comparisons |
| add | **the failure map**: per validation row the scores read so far, pool mean and variance, class, confirmed-stable flags; per training item the same from minibatch evaluations; null gate rate estimated from the run's own repeats | new `map.py` (`FailureMap.from_state(GEPAState)`, `.strata()`, `.order()`, `.null_pass_rate()`) |
| add | **GEPA plug-ins** (all hooks exist in gepa main @3d081d54, `gepa/strategies/`): `MapEvaluationPolicy(EvaluationPolicy)` — `get_eval_batch` returns contested rows + audit, `get_valset_score` the stratified estimate, `get_best_program` after a full re-read of the top 3; `StableFailureAcceptance(AcceptanceCriterion)`; `ContestedBatchSampler(BatchSampler)`; `ShrunkParetoSelector(CandidateSelector)`; `FixableMassStopper` for `stop_callbacks` | new `integrations/gepa_control.py`. To verify in the pinned commit: whether an `AcceptanceCriterion` may trigger the confirmation rollouts itself or the adapter's minibatch evaluation must be wrapped |

### 4.2 What the judge reads and writes in version 2

- Reads: the scored field in full, the metric's feedback, the step outputs of the component in question, and a
  contrast taken from the pool (another candidate's passing output on the same validation row; `track_best_outputs`
  keeps it) — not a document dump.
- Writes: a predicate with the fields it uses and two example rows it must separate; never a free-text label that only
  another LLM call can apply. Called at fit time and when the share of failures no predicate covers exceeds a
  threshold — not per mutation.
- A second, optional job with real value for the user: naming the dead clusters ("gold contradicts the corpus", "gold
  document not retrievable by BM25") so that data defects are reported instead of optimized against.

### 4.3 Where the knowledge acts in the loop

```
select parent      <- ShrunkParetoSelector: wins count only when shared or confirmed          (e)
sample minibatch   <- ContestedBatchSampler: training items some candidate solved; skip dead   (d)
run parent on it; re-run its failed items once; discard the minibatch if they pass             (c2)
reflect            <- GEPA's proposer, plain reflective dataset, nothing added
run child on it    <- StableFailureAcceptance: threshold = the run's own null pass rate        (c2)
validate child     <- MapEvaluationPolicy: contested rows + audit, parent imputation,          (c1)
                      full read on excess audit flips; RIDER's certified rejection inside the read
update map         <- every row read updates classes, signatures, fixability
stop?              <- FixableMassStopper                                                       (e)
return             <- top 3 by estimate re-read in full, best of the fresh reads               (c3)
```

### 4.4 Fit with RIDER-4D

The map policy is a second, independent source of row savings next to certified rejection (17–22 % of rows, only on
rejected candidates): it applies to every validated candidate. A stratified version of the certified test (strata
fixed by earlier candidates, uniform order inside a stratum) keeps the guarantee and is the natural way to combine
them; the paired / bounded e-process E3 of the RIDER plan already covers it. The measured facts of section 2 also
bear on RIDER's own choices: the gate on IFBench-like tasks is a re-roll, and the instance front is mostly noise.

---------------------------------------------------------------------------------------------------------------------

## 5. What would make the outcome negative

- G3 shows that sparse estimates cost accuracy in a closed loop (audit rmse > 1.6 pp twice, or DEV of the half-budget
  run clearly under plain at half budget), **and** G2 shows no difference in real gain between confirmed and
  unconfirmed gate passers. Then no part of the search-control design holds live, and GLITCHMAP is what the first
  three weeks produced: a certified diagnostic tool (with the output bug of 1.2 fixed and signatures added) and a
  documented negative result on diagnosis-as-feedback.
- Not a reason to stop: IFBench showing nothing. Its proposals do not differ (0.8 pp real sd); it is the control.

---------------------------------------------------------------------------------------------------------------------

## 6. Minimal screen plan

All on GLM 5.3 Flash, wafer/us, one seed, orx nodes of the `glitchmap` project (fixed command, committed
`node.json`), DEV for decisions, TEST untouched. Unit costs (S0.5): HotpotQA $0.00023, IFBench $0.00024, HoVer
$0.00034 per metric call; reflection call planned at $0.002.

| screen | question | design | calls | est. $ | decision rule (fixed now) |
|---|---|---|---|---|---|
| G1 | everything above | replays R1–R8 | 0 | 0 | done |
| G2 gate | do confirmed-failure passes carry more real gain, and is the null rate halved? | HotpotQA and HoVer, GLM reflection, 96 mutations each from saved pool candidates (as `ps.py`): parent on the minibatch, failed items re-run once, plain proposal, child on the minibatch twice; children that pass the plain gate are scored on 60 PARETO rows; the parent's second minibatch run is the null child. HotpotQA parents reuse their saved repeated scores; HoVer parents are scored twice | ≈ 3,400 + 4,800 | 2.8 | adopt c2 iff, pooled, plain-gate passers with confirmed failures gain ≥ 2.0 pp more on the 60 rows than passers without, 90 % bootstrap lower bound > 0, **and** the measured null pass rate under confirmation is ≤ half the plain one. Only the second holds → keep it as a cost saver iff it removes ≥ 20 % of validations and passers' mean gain does not drop by > 0.5 pp |
| G3 policy | does the map evaluation policy hold in a closed loop at half the calls? | HotpotQA and HoVer: plain GEPA at the full anchor budget (its state gives plain at 50 %) and GEPA + `MapEvaluationPolicy` (top 40 % + 10 % audit) at 50 %; at the end the policy run's top 5 and 5 random candidates are completed to full validation; DEV300 for plain@50 %, plain@100 %, map@50 % | plain 6,871 + 7,051; map 3,436 + 3,526; audit ≈ 3,200; DEV 1,800 | 7.9, of which 4.4 are the two plain anchors RIDER-4D's S4 needs anyway | mechanism: rows per later candidate ≤ 55 %; audit rmse ≤ 1.6 pp; returned candidate inside the audited real top 3 on both tasks; validated candidates per 1,000 calls ≥ 1.7 × plain. Outcome: DEV(map@50 %) ≥ DEV(plain@50 %) − 1.0 pp on the mean of the two tasks and ≥ DEV(plain@100 %) − 2.0 pp. Mechanism fails on rmse → one repair (top 50 % + 15 % audit), then stop |
| G4 integration (only if G2 or G3 passed) | do the parts hold together at a small budget? | HotpotQA, HoVer, IFBench (control): GEPA + everything that passed (+ contested sampler, shrunk selector, stopper as switches) at 35 % of the anchor budget against plain at 35 % read from the G3 anchors (IFBench: one plain run of 3,593 calls) | new arm ≈ 6,100; IFBench plain 3,593; DEV 1,800 | 3.3 | no interaction failure: mean DEV difference ≥ −1.0 pp over the three; the leader trace of the new arm is at or above plain's at ≥ 2 of 3 checkpoints (15 / 25 / 35 %) on HotpotQA and HoVer; stopper: would not have fired before the last improvement in any run. Reported with the A/A noise floor; no superiority claim from one seed |
| **total** | | | | **14.0** (9.6 if the plain HotpotQA and HoVer anchors are charged to RIDER-4D S4) | |

Power, honestly: G2 compares about 13 confirmed against about 8 unconfirmed passers per dataset at a per-child sd of
7.5 pp on 60 rows — pooled se about 2.4 pp, so only a difference of ≥ 4 pp is likely to clear the rule; the est.
difference is 3.5–4 pp (real fixers against re-rolls). If it lands between 2 and 4 pp without clearing the interval,
double the mutations once (+$2.8) rather than read tea leaves. G3's mechanism gates are measurements with small
error; its DEV gate is a non-inferiority check inside one-run noise (two plain-equivalent HoVer runs differ by 5 pp),
which is why the decision rests on the mechanism gates and the audit.

Not proposed: any screen of (a), of (b), or of another form of diagnosis in the reflection prompt.

---------------------------------------------------------------------------------------------------------------------

## Appendix A. Replay index (`docs/rethink-replays/`, stdlib only: `uv run --no-project python -I -X utf8 <script>`)

| script | content | output |
|---|---|---|
| `unpack_data.py`, `common.py` | unpack the three archives in `data/`; loaders | — |
| `r1_whole_run_anatomy.py` | budget, gate, accepted children vs parents, ancestry (20 complete runs + 4 partial) | `out/r1.txt` |
| `r2_glitchmap_anatomy.py` | coverage, verdicts, what the judge saw, certification power, deterministic signatures and their fate | `out/r2.txt` |
| `r3_noise_and_failure_map.py`, `r3b_null_gate_empirical.py` | test–retest flips, null pass rate of the gate (model and empirical, with confirmation), dead / contested per run | `out/r3.txt`, `out/r3b.txt` |
| `r4_proposal_structure.py` | variance components, mode-conditioned vs plain diversity, honest best-of-k, gain vs minibatch failures | `out/r4.txt` |
| `r5_failure_map_validation.py` | row classes, reading orders, early stop, probe designs for sibling selection | `out/r5.txt` |
| `r6_gate_selection_budget.py` | gate by training-item status, re-roll share, are Pareto wins kept, budget curve | `out/r6.txt` |
| `r7_sparse_validation_policy.py`, `r7b_sparse_vs_fresh_evaluation.py` | causal replay of the map policy over whole runs; check against fresh evaluations | `out/r7.txt`, `out/r7b.txt` |
| `r8_inference_detector_bar.py` | inference-time bar on MORPHEN DEV rows | `out/r8.txt` |

## Appendix B. Limits of these replays

- Trajectories are held fixed: a policy replay says what a rule would have read and estimated on the candidates plain
  GEPA produced, not which candidates a changed search would produce.
- 12 of the 20 complete whole runs used GPT-6 Luna as reflection LM (task model GLM); the gate and child statistics
  are similar for the 8 GLM-reflection runs (accepted children +2.03 pp, 67 % better than the parent) but rest on
  fewer runs. The GLM stand ran on open-inference, the Luna stand and the screens on wafer/us; nothing here compares
  scores across providers, only within-run quantities.
- Test–retest noise comes from 19 (HotpotQA) and 12 (IFBench) candidates of one pool on 60 rows; HoVer has none.
  The null gate rates are measured on validation rows and applied to training minibatches.
- "Dead" means "not solved by any candidate of that run"; a longer or different search can solve some of them
  (children improve 7 % of such rows).
- The certification-power table assumes annotator sensitivity 0.75–0.85 and a 2 % false-fire rate; the saved runs do
  not contain per-annotator labels to estimate them.
- The fate-by-signature table links base-program traces to GEPA validation rows by position (taxonomy traces are
  PARETO[100:300] in order); signatures are a first pass written for this analysis, not tuned.
- All validation gains quoted are selection-optimistic; DEV exists only for each run's final program.
