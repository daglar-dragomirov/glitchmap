# GLITCHMAP — verdict and the AdaMAST question (independent review, 2026-12-05)

Reviewer: Fable 5.2. No model API call, no server access, no commit; existing files untouched. Every script and
its output is in `docs/fable-20261205-verdict/` (`x*.py` → `out/x*.txt`).

Source tags used below: **[S n]** = `docs/SCREENS.md` line n; **[A n]** = `docs/ANALYSIS.md` line n;
**[T n]** = `docs/TASKMAP-ROUND-20261205.md` line n; **[R n]** = `README.md` line n;
**[x1]…[x8]** = `docs/fable-20261205-verdict/out/x<k>_*.txt`; run ids are orx runs.

---

## 0. The verdict on one screen

1. **Stop GLITCHMAP as an optimizer add-on.** Three consumers were tried (diagnosis text in reflection, carried
   evaluator, fixability sampler). None has a demonstrated effect, and for the sampler the first-principles
   ceiling is +0.01…+0.04 pp [x6]. This is a stop for a real reason (no lever), not because of the three REJECTs:
   those three rules could not have passed (§1.1–1.2).
2. **Pivot, narrow and cheap: GLITCHMAP = the outcome-grounded measurement layer under any failure taxonomy,
   AdaMAST's included.** The one thing GLITCHMAP owns that no taxonomy tool has is the outcome matrix
   (rows × programs × re-reads). From it, with no LLM, the *fate* of a failure is predictable: AUC 0.79–0.97 on 11
   of 12 tasks, tool-using ones included [x7, x7c]; named modes — hand-written or LM-induced — reach ε² 0.35 on one task and ≈ 0 on the other two
   where the map's three classes reach 0.32–0.61 on the same kind of pairs [S 445, x7].
3. **Beating AdaMAST at its own game is unlikely** (≤ 15 %): its game is "taxonomy text makes agents better" with
   frontier models on SWE-bench / Terminal-Bench, and "works without labels". Where GLITCHMAP can be unbeatable:
   **validity, actionability and cost of a taxonomy wherever outcomes exist** — and it can take AdaMAST's codes as
   input, certify and annotate them, which makes "AdaMAST + GLITCHMAP ⊇ AdaMAST" true by construction (§3).
4. **Next nodes, total ≤ $8, hard cap for the pivot $15:** N1 "AdaMAST codes vs fate on the same failures" ($2–3),
   N2 "P1-null: parent re-run arm" ($0.7), N3 "the same on tool-using tasks" ($2–4). Kill criterion in §5.
5. **Four statements in the repo need correcting** before anyone quotes them: the AdaMAST "−1.28 pp" claim,
   P1's "repair", "+1.67 pp PARETO in 4 of 4 runs", and the undisclosed `review_required` Luna taxonomy (§1.4, §5.4).

---

## 1. What the raw outputs say (re-derived)

### 1.1 P5a / P5b: the rule could not pass, and the lever is too small to matter

| fact | value | source |
|---|---|---|
| Run-to-run sd of best PARETO, full-budget GLM GEPA, stock settings | HotpotQA 1.71 pp (n 3), HoVer 2.15 (n 4), IFBench 1.74 (n 3); sd of a difference of two runs 2.42 / 3.04 / 2.46 pp | [x4] A |
| The same program, DEV300, read in four nodes | HotpotQA 77.33 / 78.33 / 76.67 / 76.0 (sd 0.99); HoVer 71.33 / 69.33 / 69.0 / 70.0 (sd 1.03) | [x4] B; result blocks of G3, f2da5116, e0bab3e2, 53305fef |
| Half-width of the paired DEV300 interval | 3.17 pp HotpotQA, 4.72 pp HoVer → the clause "lower bound ≥ −3" needs an *observed* gain ≥ +0.17 / +1.72 pp | [x4] C |
| P(the DEV clause holds on both tasks) for the **same program read twice** (A/A) | **10.9 %** | [x4] C |
| P(REJECT) under the P5 rule | 89.7–90.8 % at zero effect; 76.7–79.9 % at a true +1 pp; 60.0–63.7 % at +2 pp; 43.2–45.9 % at +3 pp | [x4] C |
| P(ADOPT) at zero effect / at a true +2 pp | 3.2–3.9 % / 23.2–29.3 % | [x4] C |
| Observed d(best PARETO): +2.34, 0.0, +1.34, +3.0 pp | = 0.00–0.99 sd of a run-to-run difference; all four use the same two baseline runs (G3 plain: 76.33 and 69.33, both below their anchors' means 77.78 and 70.17) | [S 816–844], [x4] A, D |

So "better or equal in 4 of 4 runs, +1.67 pp mean" [T 30] is four dependent comparisons against two below-average
baseline draws, each under one sd. It is not evidence of a gain.

The more important number is the **ceiling of the mechanism**. In the G3 plain baseline, proposals whose every
shown failure sat on a dead row were 6 of 48 (HotpotQA) and 8 of 59 (HoVer); **none was accepted**, so each cost 6
metric calls: 0.5 % and 0.7 % of the budget. 95.6 % / 94.9 % of the budget is full validation of accepted
children. With the measured second-half gain (+1.20 / +3.83 pp per doubling), returning that budget is worth
**+0.01 / +0.04 pp** [x6]. The bound covers the "wasted proposal" route; the "better minibatch" route changes at
most the 9–12 % of minibatch rows that were dead [x6]. A whole-run node with a +1.0 pp threshold was testing an
effect two orders of magnitude below its resolution.

**Consequence.** The orx "scientific stop after three failed nodes" fired on three *uninformative* nodes, not on
three negative results. The correct reason to drop the sampler is the ceiling, and it was computable for free from
G3's saved trace before P5 was launched ($11.1 for P5a + P5b [S 816, 834]).

### 1.2 P2: clause (iv) fails an A/A test nine times in ten; what P2 does show

Clause (iv) is the same DEV clause: an identical program fails it on both tasks 89 % of the time [x4]. P2's
verdict by rule came from (i) on HoVer (×1.49 against ×1.6) [S 691]. What P2 shows of substance is not in its
rule: **40 vs 22 validated candidates on HotpotQA and 33 vs 23 on HoVer bought no DEV gain** (−0.33 [−3.33, +2.67],
−3.0 [−8.0, +2.0]) [S 690, 695]. Throughput is not GEPA's bottleneck at this budget on GLM; any "cheaper
evaluation" consumer can only save money, not raise the score. That closes the evaluator line more firmly than
the rule did.

### 1.3 P1: the "5–10× repair effect" is an outcome-flip prediction, not demonstrated repair

P1 has no null arm. "Repair" = the child solves a row the parent failed [S 632]; a child that is the *same
program run again* also does that. Evidence that this matters:

| quantity | dead rows | hard rows | easy rows | source |
|---|---|---|---|---|
| P1 "repair" (child vs parent), HotpotQA | 6.62 % of 589 | 35.98 % of 239 | 55.56 % of 54 | [S 674], run 323267fc |
| **Re-roll null**: the same program fails, then passes at another read (cache off, PS screens, 60 val rows, 15 programs) | 0.8 % [0.0, 1.8] (7 rows) | 17.4 % [11.4, 22.3] (5 rows) | 62.6 % [48.1, 74.2] (48 rows) | [x3c] |
| ratio hard / dead | — | P1: 5.43 [3.74, 8.75]; re-roll alone: **21.1** | — | [S 674], [x3c] |
| G2: failed minibatch items that flipped on a plain re-run of the parent, all classes together | — | 40 of 133 (30.1 %) HotpotQA; 36 of 138 (26.1 %) HoVer | — | [S 248] |
| P1 "repair" of all non-dead failures (hard + easy) | — | (86 + 30) / 293 = 39.6 % HotpotQA; (84 + 19) / 340 = 30.3 % HoVer | — | from [S 674–675] |

P1's fixed rule (ratio ≥ 2, interval above 1, dead ≤ 10 %) would be passed by a "proposer" that only re-runs the
parent. The proposer-attributable part on non-dead rows is the gap between 30–40 % (P1) and the re-roll rate (G2:
26–30 % over all classes, so ≈ 32–36 % once the near-immovable dead rows are taken out; [x3c]: 17 % on hard and 63 %
on easy rows): a few points, not established as different from zero. On dead rows it is ≈ +6 pp
(6.62 − 0.8) on HotpotQA. So the honest statement is: **the carried class predicts whether a failed outcome will
flip (5–20×); most of the flip is what a re-read does anyway.** I proposed P1's rule in the 12-04 analysis without
a null arm; that was my error. The fix is one node (N2, §5).

Note on a trap: the same-parent re-reads inside saved RIDER GEPA runs of HotpotQA / HoVer are DSPy cache hits
(0 of 21, 0 of 83, 0 of 20 changed [x3b]); they cannot serve as a null. The PS screens run with the cache off
(`experiments/xm/xm.py` lines 96, 125–127), which is why [x3c] uses them.

### 1.4 The proposal screens and the AdaMAST claim

Re-derived over all 252 mutations of PS0–PS5 [x1]:

| arm | all mutations | where the arm changed the reflective dataset ("acted") | where it did not ("inert") |
|---|---|---|---|
| plain_b (null) | −0.15 [−0.82, +0.52] (n 252) | — | — |
| AdaMAST enricher | −1.07 [−2.39, −0.03] (n 156) | **−0.22 [−1.19, +0.62] (n 90)** | **−2.22 [−5.01, −0.08] (n 66)** |
| GLITCHMAP frozen | −0.51 [−1.30, +0.23] (n 252) | +0.64 [−0.21, +1.43] (n 87) | −1.12 [−2.26, −0.10] (n 165) |

- **The published AdaMAST number is carried by mutations where the enricher did nothing.** [R 88] and [S 125]
  say the enricher makes a mutation worse by −1.28 pp [−2.82, −0.06]. Where it acted the effect is
  −0.22 [−1.19, +0.62]; with the GEPA team's own model pair, +0.05 [−1.25, +1.30] (n 16) [S 165]. An arm cannot
  hurt by injecting nothing. The defensible sentence is "no effect at the step where it acts (±1 pp)".
- **An unexplained deficit of inert arms.** Every inert enricher-arm child: −1.23 [−2.10, −0.45] vs plain,
  −0.65 [−1.48, +0.12] vs plain_b (n 318); clustered by mutation against the mean of both plain samples
  −0.95 [−1.86, −0.15], t = −2.22 (194 mutations) [x1] B. It is heterogeneous (HotpotQA −1.27 vs plain_b,
  IFBench +0.62; GLM reflection −1.70, Sonnet +1.60) and post hoc. Either chance or an arm-order artefact
  (arms are proposed sequentially in fixed order, `experiments/screens/ps.py` lines 100–290). [S 137–140] noticed
  it and left it open. Until it is resolved, "acted minus the same arm's inert level" is the cleaner contrast:
  AdaMAST +2.00 [−0.28, +5.00], GLITCHMAP +1.76 [+0.46, +3.18] [x1] D — which says the screen may have
  *under*-stated both tools by about a point. Do not build on it; do not ignore it.
- **One taxonomy used in these screens had failed AdaMAST's own gate.** The Luna HotpotQA AdaMAST taxonomy is
  `review_required`: κ 0.159 [−0.097, 0.485] on 17 errors, history 0.697 / 0.278 / −0.143 / 0.530 / 0.159
  (`results/xm-luna-20261202/report.json`, ≈ line 750; `tax/hotpotqa/adamast/manifest.json`). It was used in the
  Luna whole run and in the PS0–PS4 HotpotQA arms. README and SCREENS do not say so. A comparison with a
  competitor's method must not run on an artefact that method itself rejected, or must say so in the headline.
- **Power of the screen.** sd of plain_b − plain per mutation: 6.48 pp (HotpotQA), 3.42 pp (IFBench); 80 % power
  for +1.0 pp needs 330 / 92 mutations [x1] E. The screens had 24–65 per cell. "Diagnosis as text is dead" should
  read "≤ +1.4 pp per acted mutation, unproven".
- Post hoc only: component targeting where it acted, +1.22 [+0.09, +2.38] vs plain_b (n 28) [x1] A. One subgroup
  among about twenty; a hypothesis at most.

### 1.5 Smaller points

- **A2 is a tautology**: rows no candidate solves cannot move an argmax [S 803–804 says so itself]. It needed no
  node.
- **G4u-r ADOPT** rests on a rule that "a constant does almost as well" [T 44]; it is not evidence for the map.
- **Money and information.** One-seed whole-run comparisons: G3 $7.23, G4u + G4u-r $11.82, P2 $14.46, P5 $11.10
  [S 470, 560, 683, 816, 834], plus the Luna whole runs ($22, owner's figure): ≈ $67, and not one resolved its
  question. Randomized step-level nodes and free replays: PS0–PS4 $16, G2 $2.74, G5 / G5r / G6 $0.07, P1 $1.56,
  A1 $0.10 [S 244, 311, 376, 439, 668, 752] — each returned a usable answer. This is the main methodological
  lesson of the programme and it carries to RIDER-4D and MORPHEN.

### 1.6 Signals that were overlooked

| signal | number | source |
|---|---|---|
| **Fate is predictable from the carried map.** Unit: a row the run's seed program fails; outcome: the run's best program solves it; predictor: the row's solve rate in the *other* runs | AUC HotpotQA 0.957 [0.937, 0.970], HoVer 0.896, AIME 0.849, IFBench 0.831, LiveBench 0.791, PUPA 0.609; tool-using / code tasks (small n): BFCL 0.966, BIRD 0.851, NatPlan 0.852, GPQA 0.831, ToolHop 0.800, LCB 0.785 | [x7], [x7c] |
| …and far better than any *named* mode tested | ε² of dead / hard / easy: 0.613 / 0.397 / 0.315 (HotpotQA / HoVer / IFBench) vs hand signatures 0.352 / 0.017 / −0.018 and LM-induced modes 0.123 / 0.004 / −0.025 in G6 (different rows and runs: order of magnitude, not a paired test) | [x7], [S 445] |
| Dead / hard / easy pairs solved by the best program | HotpotQA 1.3 % / 42.9 % / 90.9 %; HoVer 3.7 / 43.3 / 86.3; IFBench 5.9 / 53.6 / 80.8 | [x7] |
| **Works from the first run** (no earlier run: the run's own first quarter, 3–7 candidates) | AUC 0.68–0.86 on five tasks (PUPA 0.64) against 0.82–0.96 for the carried map on the same pairs | [x7b] 1 |
| **The class of a row is reliable** between two disjoint halves of the saved runs | Cohen κ 0.86 HotpotQA, 0.79 HoVer, 0.76 LiveBench, 0.65 AIME, 0.57 PUPA; "dead in one half, easy in the other": 0.00 % everywhere | [x7b] 2 |
| **Transfers across task models** | GLM map → qwen3-14b fates, HotpotQA: AUC 0.853 [0.808, 0.889]; of 45 GLM-dead rows 40 are never solved by any qwen candidate. Reverse: of 73 qwen-dead rows 39 are solved by GLM. IFBench weaker: 0.69–0.72 | [x7b] 3 |
| **Most step-level disagreement between candidates is re-roll noise** (within-program / between-program disagreement on a row) | flaky share 0.81 [0.68, 0.94] HotpotQA (contested rows 0.76), 0.73 [0.66, 0.80] IFBench | [x3d] |
| **A static "contested rows only" validation set selects as well as the full set** (select on half A, score on half B, 200 splits per run) | regret −0.22 [−0.48, 0.00] / +0.18 [−0.05, +0.40] / +0.02 [−0.12, +0.12] pp at 40 % / 55 % / 26 % of the rows; a random subset of the same size loses 0.73 / 0.69 / 0.79 pp | [x5] |
| The AdaMAST judge fires on perfect rollouts | 9 of 29 = 31.0 % [17.3, 49.2]; assignment-free lower bound 25.0 % | [x2] |

The asymmetry in the transfer row is itself a capability: *dead for the stronger model stays dead for the weaker*
(item defect or structural limit), *dead for the weaker only* is a capability gap. Two models separate "the item
is broken" from "this model cannot do it" without a human audit.

---

## 2. Potential, by component

| component | status after this review | value | for whom |
|---|---|---|---|
| Outcome matrix store (`TaskMap` counts across runs) | **keep; this is the asset** — reliability κ 0.57–0.86, fate AUC 0.79–0.97 | high | anyone who runs an optimizer or an eval more than once |
| `FailureMap.estimate(audit_shift="js")` | keep — 20–35 % lower error than a random subset [T 39] | medium (saves evaluation money) | eval-heavy loops; RIDER-4D |
| `TaskMap.ceiling` + defect labels | keep — A1: 30 of 36 HotpotQA dead rows are item defects, ceiling ≈ 90 % [S 767, 771–774] | medium-high (changes what a reported score means) | benchmark users, dissertation tables |
| Deterministic signatures + counting certification | keep — certified predicates fire on ≤ 2 % of passes in all three of G5 / G5r / G6 [S 461–463] | medium | the MODE layer of §3c |
| Fixability sampler (proposer) | **drop as a claim**, leave the function — ceiling +0.01…+0.04 pp [x6] | ≈ 0 | — |
| `CarriedMapPolicy` (evaluator) | **drop** — P2: more candidates, no gain; replace by the static contested-rows option if cost matters [x5] | low (cost only) | — |
| Diagnosis text in reflection (1.x planner / enricher / causal check) | **shelve** — ≤ +1.4 pp per acted mutation, unproven; needs ≥ 330 mutations per cell to see +1 pp | low, uncertain | — |
| LM induction of modes | **shelve** — unstable across split seeds (coverage 97.7 / 84.1 / 43.2 % on HotpotQA) [S 455–456] | low | — |
| Claude Code plugin | **shelve** — AdaMAST's product turf, no outcome signal in a live session [A 92–93] | low under these constraints | — |
| The PS screen harness (randomized step-level A/B with a null arm) | keep as an internal instrument | high for the owner's other projects | RIDER-4D, MORPHEN |

Honest size: GLITCHMAP is not a method that raises benchmark scores. It is an instrument. Its realistic ceiling
under the owner's constraints is (a) a dissertation chapter and a tool or findings-level paper on outcome-grounded
failure taxonomies, and (b) permanent instrumentation inside RIDER-4D and MORPHEN. A standalone main-track
ACL / ICML paper needs agentic benchmarks with frontier models and is ≈ 15 %.

---

## 3. The central question: GLITCHMAP against AdaMAST

### 3a. What AdaMAST does, where it is strong, where it is weak

**What it does** [A 24–56]: traces → a three-axis code list (A system, B role, C domain; ≈ 17 LLM calls) → an
agreement gate (4 annotators of the *same* model, 5 traces per round, ≤ 5 rounds, accept iff macro Fleiss κ over
*used* codes ≥ 0.75 and coverage ≥ 0.70) → a score-blind, contrast-free judge (one call per trace, quotes not
verified) → consumers: code counts as feedback for agentic-system search, runtime checkpoints in Claude Code /
SWE-agent, best-of-5 trajectory selection, and the GEPA enricher (all occurrences appended to the reflective
examples).

**What it claims** (arXiv 2607.16387 abstract page, read 2026-12-05; GEPA blog as quoted in [A 49–56]; not opened
with `orx paper` here — verify before citing): taxonomy-coded diagnoses beat free reflection on all five test
benchmarks of agentic-system search; SWE-agent on SWE-bench Verified Mini 60 % → 70 %; Claude Code runtime skill
64.0 % → 70.7 %; AdaMAST-Judge best-of-5 on Terminal-Bench 2.0 +8–15 pp Pass@1; about 10× vocabulary compression;
closer to expert annotation than a hand-built vocabulary; GEPA blog +2.3 / +8.6 / +9.7 pp (Haiku 4.5 + Sonnet 4.6,
three seeds).

**Where it is genuinely strong** — say this plainly:
- It needs **no outcome label**. It works on a single live conversation; GLITCHMAP's map does not exist there.
- Its judge carries real signal without labels: it fires on 78.4 % of imperfect and 31.0 % of perfect rollouts
  [x2], i.e. AUC ≈ 0.74 for the binary "any code" signal as a blind failure detector on IFBench with GLM. That is what makes best-of-k selection work.
- It is a shipped product (pip, plugin, 7 trace formats, dashboard) with paper-level results on real agent
  benchmarks.

**Where it is weak — measured in this repository:**

| # | weakness | evidence here | source |
|---|---|---|---|
| 1 | **No outcome validity.** A "failure" code lands on ≥ 25 % (point 31 %) of perfect rollouts; only 2 of 15 observed codes fire more on failed than on perfect runs with a lower bound above zero | exact replication of the GEPA team's pipeline, IFBench, GLM, seed 1 (join verified) | [x2] |
| 2 | **The gate measures self-consistency on 5 traces and is unstable.** κ history within one generation: −0.029 → 0.947 → 0.962 → 0.857 → 0.893 (HoVer), 0.919 → 1.0 → 0.610 → 0.668 → 0.906 (IFBench). Same task (HotpotQA), same task model: accepted at κ 1.00 when GLM annotates, rejected at κ 0.159 when Luna annotates | manifests | `results/xm-20261130/tax/*/adamast/manifest.json`, `results/xm-luna-20261202/report.json` |
| 3 | **No measurable effect at the step where it acts.** −0.22 [−1.19, +0.62] (n 90, GLM / Luna reflection); +0.05 [−1.25, +1.30] (n 16) with Haiku 5.5 + Sonnet 5.5 | PS0–PS5 | [x1], [S 165] |
| 4 | **No whole-run effect on GLM.** −0.1 [−2.1, +1.9] pooled over 900 items | xm-20261130 | [A 152] |
| 5 | **Says nothing about what to do.** No fixability, no "flaky vs systematic", no "item defect vs model failure", no prevalence interval, no persistence across runs | design | [A 104, 107–109] |
| 6 | **Cost grows with every rollout** (judge $0.22 vs $0.03 over three optimizations) and the gate is slow on a cheap model (≈ 1.5 h per round on GLM in RIDER) | | [A 167, 62–63] |
| 7 | **One induction draw, no stability measure.** Not measured for AdaMAST here; GLITCHMAP's own LM induction failed exactly this test (G6) | to be measured in N1 | [S 448–462] |

Caveat on 3–4: they are GLM- and step-level results on three fixed DSPy pipelines. They do not refute the paper's
agentic results with frontier models; they show the effect does not appear where we can measure it cheaply.

### 3b. What GLITCHMAP can do that AdaMAST does not

| capability | what is demonstrated | honest status |
|---|---|---|
| Per-row solvability that holds across runs | corr 0.79–0.99 between halves; class κ 0.57–0.86; never dead ↔ easy [x7b] | solid |
| **Fate prediction** for a failure | AUC 0.79–0.97 on 11 of 12 tasks; 0.68–0.86 from the run's own first quarter; 0.85 across task models on HotpotQA [x7, x7b, x7c] | solid as prediction; PUPA is the counter-example (0.61) |
| Dead / hard split and "repair" (P1) | the class predicts outcome flips 5–20× [S 674–675, x3c] | **prediction, not repair**: re-roll explains most of it (§1.3). N2 decides |
| Item defect vs model failure (A1) | HotpotQA 30 of 36 dead rows are item defects; HoVer 18 of 21 genuine (unretrieved bridge entity); IFBench 3 of 3 contradictory instructions [S 767–779] | solid, cheap ($0.10); labels are by hand, one annotator |
| Stochastic vs program-attributable failure | flaky share 0.73–0.81 at the step level [x3d] | new, from two tasks; needs one replication |
| Cheap estimation with JS shrinkage | 20–35 % lower error than a random subset [T 39]; rmse 0.67 / 1.66 pp in a live loop [S 693] | solid |
| Counting certification of a predicate | certified predicates fire on ≤ 2 % of passes in three runs [S 461] | solid; induction of the predicates is the unstable part |

The structural point: **the label that predicts what will be fixed is not a description of the trace; it is the
row's history.** A named mode has to add information on top of that history to earn its place. No named mode
tested here does (G6), and AdaMAST never asks the question.

### 3c. Design: the GLITCHMAP taxonomy — FATE × MODE, certified by outcomes

**Layer 0 — the outcome matrix.** Rows × programs × re-reads. Minimum: scores; two reads of a sample of
(row, program) cells; three or more candidate programs, or one earlier run.

**Layer 1 — FATE (no LLM, measured).** Every failure gets exactly one class:

| class | definition from the matrix | lever it routes to |
|---|---|---|
| `defect` | never solved by any program, confirmed dead for a second (stronger) model or by a targeted audit read | fix the benchmark; report the ceiling |
| `structural` | never solved, item valid | change structure, tools, retrieval — not the prompt (HoVer bridge entity, [S 775]) |
| `flaky` | the same program flips between reads | decoding, voting, retries; more reads in the acceptance gate |
| `program-dependent` | stable within a program, differs between programs | reflection / prompt optimization; the only class where a contrast pair exists |
| `regression` | stable pass in the parent, stable fail in the child | guard set; revert |

**Layer 2 — MODE (names).** Deterministic signatures (κ = 1 by construction) plus **any external code list —
AdaMAST's, MAST, a hand list**. A code is admitted only if, on held-out rollouts:
(i) lift P(fire | fail) − P(fire | pass) has a lower bound above 0;
(ii) it fires on ≤ 5 % of passing rollouts;
(iii) test–retest of the judge on the same trace: κ lower bound ≥ 0.6 (replaces "4 annotators on 5 traces");
(iv) **incremental validity**: it adds ε² with a lower bound above 0 to the prediction of pass / fail or of fate,
*given the row's FATE class*;
(v) for induced lists: it reappears in ≥ 2 of 3 induction draws.

**Layer 3 — the card.** Per FATE × MODE cell: prevalence with an interval, share of the total loss, observed fix
rate across runs, flaky share, the lever, one contrast pair when the class has one.

The design does not compete with AdaMAST on naming — where GLITCHMAP's own induction failed three nodes in a row.
It takes AdaMAST's names as input and returns them certified, pruned and annotated. "Strictly stronger" then holds
by construction on every axis except label-free use.

**Where it must win, and what we have today:**

| metric | AdaMAST raw | GLITCHMAP today | proven by |
|---|---|---|---|
| M1 false-fire on passing rollouts | 31 % [17, 49] (IFBench) [x2] | ≤ 2 % for certified predicates [S 461] | N1 (same traces, three tasks) |
| M2 codes with lift lower bound > 0 | 2 of 15 [x2] | all, by rule | N1 |
| M3 fate prediction (ε² / AUC of "the optimizer's best program solves it") | not measured; G6's LM modes 0.00–0.12 | 0.32–0.61 / 0.79–0.97 [x7] | N1, N3 |
| M4 defect flagging against A1's hand labels | not measured | by construction (dead + audit) | N1 |
| M5 stability (same failure, same cell on a re-run) | κ swings −0.03…1.0 on 5 traces | class κ 0.57–0.86 [x7b] | N1 |
| M6 cost per 1,000 judged rollouts | ≈ $0.46 on GLM (207 calls, $0.0956: replica `summary.json`) | FATE: $0; MODE: only failing rows of the `program-dependent` class | N1 |
| M7 downstream gain in an agent or optimizer | paper: +6.7…+10 pp (frontier models) | none shown | not attempted (§3e) |

**Nodes (rules fixed here, before any run):**

| node | question | design | cost | decision rule |
|---|---|---|---|---|
| **N0** (free replays; done here) | Does the fate axis exist, from run one, across models, on tool-using tasks? | [x7], [x7b], [x7c] | $0 | reported: yes on 11 of 12 tasks; PUPA no |
| **N1** AdaMAST codes vs fate | On the same base-program rollouts, do AdaMAST's codes discriminate, and do they predict fate beyond the map? | HotpotQA / HoVer / IFBench; existing accepted GLM AdaMAST taxonomies (`results/xm-20261130/tax`); stock AdaMAST judge, GLM, twice on every base rollout of the 300 PARETO rows (pass and fail); fates from `experiments/screens/data/gepa_fates.json`; A1 labels | **$2–3** (≈ 1,800 judge calls ≈ $0.9, rollouts ≈ $0.6, margin) | **GLITCHMAP WINS** iff on ≥ 2 of 3 tasks: ε²(fate class) − ε²(AdaMAST first code) has a row-bootstrap lower bound > 0 **and** AdaMAST's false-fire on passing rollouts ≥ 15 %. **MERGE** iff additionally ≥ 1 AdaMAST code passes (i)–(iv) on ≥ 2 tasks (then AdaMAST's codes become the MODE layer). **ADAMAST HOLDS** iff its ε² ≥ fate ε² − 0.02 on ≥ 2 tasks. Otherwise INCONCLUSIVE |
| **N2** P1-null | Is "fixability" repair or re-roll? | P1's harness unchanged plus a third arm by coin flip: the "child" is the parent run again on the same 3 rows; 200 per arm per task | **$0.7** | **REPAIR** iff on both tasks [child − re-run] repair on hard rows ≥ 5 pp with a lower bound > 0 and ≥ 2 × the same difference on dead rows. Else **FLIP PREDICTION**: reword P1 everywhere, the proposer consumer is closed for good. Either answer is used by Layer 1 |
| **N3** tool-using tasks | Does N1 hold where AdaMAST was built to work? | ToolHop + BFCL (+ tau2 if a second run exists): 3 reads of the base program per row, AdaMAST `generate` + judge on GLM, fates from the saved runs; pooled over tasks | **$2–4** | **HOLDS** iff pooled fate AUC ≥ 0.75 with a lower bound > 0.65 and AUC(fate) − AUC(number of AdaMAST codes) > 0 with a lower bound > 0. Fate AUC < 0.70 → kill (§5) |

Power check for N1, done before proposing it: the fate ε² intervals are [0.53, 0.69], [0.32, 0.48], [0.17, 0.47]
[x7]; LM-mode ε² in G6 was ≤ 0.12 with a difference interval about ±0.05–0.2 [S 446]. If AdaMAST's codes behave
like G6's modes the rule resolves on at least two tasks; if they reach 0.3+ it correctly says ADAMAST HOLDS.

### 3d. Capabilities no failure-taxonomy method offers today

(Novelty is asserted against AdaMAST and what is in this repo, not against the literature: see §6.)

1. **Failure fate forecast.** Before spending optimizer budget: which failures will be fixed, and the headroom
   (ceiling) of the task. AUC 0.79–0.97; from the first quarter of the first run 0.68–0.86.
2. **Noise vs program.** 73–81 % of step-level disagreement is re-roll. No taxonomy separates "the agent is
   unreliable here" from "the agent is wrong here"; the levers are different (voting / retries vs prompt work),
   and G2 already showed the cost of ignoring it: a parent re-run passes GEPA's gate 33 % of the time [S 259].
3. **Benchmark defect audit as a by-product.** Never-solved rows + a $0.10 targeted read found that 10 % of
   HotpotQA PARETO cannot be scored by any program [S 773–774]. Two models make it label-free (§1.6, transfer row).
4. **Taxonomy referee.** Any code list — AdaMAST's, MAST, a hand list — gets lift, false-fire, test–retest,
   incremental validity over the row's history. Nobody certifies taxonomies against outcomes today; AdaMAST's
   gate certifies them against themselves.
5. **Incremental-validity test for a named mode**: "does this label tell me anything the row's history does not?"
6. **Validation-set distillation.** Contested rows only: the same pick at 26–55 % of the rows; a random subset of
   that size loses 0.7–0.8 pp [x5].
7. **Regression typing.** Break rate by class: hard rows 38.9 %, easy 9.7 % [x3c] — which rows a guard set needs.
8. **Capability gap vs item defect from two models** (dead for both vs dead for the weaker one only).
9. **A rule-power check before a node is launched**: run-to-run sd, A/A pass probability, n needed [x4]. It would
   have flagged P5's rule and clause (iv) of P2 before the two nodes cost $25.

### 3e. Can GLITCHMAP beat AdaMAST at its own game?

| AdaMAST's game | can GLITCHMAP win it? | probability | why |
|---|---|---|---|
| Taxonomy feedback improves an agent / optimizer (SWE-bench Mini, Terminal-Bench, GEPA) | unlikely to be demonstrable | **10–15 %**, ≥ $250 with multi-seed frontier runs | both tools are null at the step level here; one-seed whole runs cannot resolve ±3 pp |
| Agreement with expert failure annotation | no | ≈ 10 % | FATE is not a naming scheme; GLITCHMAP's naming layer failed G5 / G5r / G6 |
| Label-free judge for best-of-k selection or a live session | no | ≈ 5 % | the map needs outcomes; this is AdaMAST's home |
| **Validity of a taxonomy against outcomes** (M1, M2) | yes | **≈ 75 %** | already 31 % vs ≤ 2 % on one task |
| **Actionability: predicting what will be fixed** (M3) | yes | **≈ 70 %** on QA pipelines, **≈ 55 %** on tool-using tasks | [x7], [x7c]; AdaMAST's codes unmeasured |
| **Defect / noise / capability separation** (M4, 3d-2, 3d-8) | yes, uncontested | ≈ 80 % | AdaMAST has no such axis |

So: do not aim at "a better AdaMAST". Aim at **the layer AdaMAST lacks** and make AdaMAST's output one of its
inputs. That position is defensible with $5–8 of nodes; the other costs hundreds and probably fails.

---

## 4. Directions, with probabilities and costs

| # | direction | hypothesis and why it might work | cheapest decisive node | cost | P(pays off) |
|---|---|---|---|---|---|
| D1 | **Outcome-grounded taxonomy + referee** (recommended) | fate beats named modes on validity and actionability; AdaMAST's codes add little beyond the row's history. Free replays already show the fate axis on 11 of 12 tasks | N1, then N3 | $2–3 + $2–4 | 70 % for N1; 55 % for N1 and N3 together; ≈ 15 % for a main-track paper, 40–50 % for a chapter plus a tool / findings paper |
| D2 | P1-null | repair is partly real after subtracting the re-roll | N2 | $0.7 | 50 % REPAIR; informative either way |
| D3 | Flaky routing | for `flaky` failures, 3-sample voting or a retry beats a prompt edit per dollar. On contested rows 76 % of disagreement is re-roll [x3d] | base and best program, 3 reads per row, majority vs single, on the contested PARETO rows of two tasks; compare with GEPA's whole-run gain per dollar | $1–2 | 35 % |
| D4 | Rule-power check as a shipped function | every whole-run rule is simulated A/A with the measured sd before launch | none: [x4] is the prototype | $0 | 90 % (saves money in RIDER-4D and MORPHEN at once) |
| D5 | Contested-rows validation set for GEPA | the same pick at ≈ half the validation cost [x5] | non-inferiority is not resolvable at one seed [x4]; needs ≥ 4 task-runs pooled | $8–10 | 55 %, and the prize is only ≈ $2 saved per run → **do not run now**; ship as a documented option |
| D6 | Resolve the inert-arm deficit of the PS screen | arm order in the proposal loop biases later arms by ≈ −1 pp | PS0 re-run with the arm order randomized per mutation, HotpotQA, GLM, 120 mutations, arms plain / plain_b / plain_c only | $3–4 | 30 % that an artefact is found; matters only if the screen is used again |
| D7 | Beat AdaMAST downstream with fate-routed reflection in agents | route only `program-dependent` failures to reflection | multi-seed, frontier models | ≥ $250 | 10–15 % → **drop** |
| D8 | Live plugin | certified live diagnosis | — | large | ≈ 10 % → **shelve** |

---

## 5. Verdict

### 5.1 One path

**Reposition GLITCHMAP as the outcome-grounded failure taxonomy and taxonomy referee ("measured, not named");
stop every optimizer-consumer line; spend at most $15 to find out whether the position holds; whatever the answer,
keep the reporter and the rule-power check as instrumentation in RIDER-4D and MORPHEN.**

### 5.2 Drop

Fixability sampler as a claim; `CarriedMapPolicy`; further diagnosis-in-reflection variants; LM induction of
modes; the plugin; any further one-seed whole-run comparison node in this project.

### 5.3 Next three nodes

1. **N2 P1-null** ($0.7) — first, because it is cheapest and fixes the definition of the `flaky` and
   `program-dependent` classes that N1 and N3 report against.
2. **N1 AdaMAST codes vs fate** ($2–3).
3. **N3 tool-using tasks** ($2–4) — only if N1 ends GLITCHMAP WINS or MERGE.

D4 (rule-power check) costs nothing and should precede any future whole-run rule in any of the three projects.

### 5.4 Kill criterion

Freeze GLITCHMAP at 2.1 as an instrumentation library, with no further nodes, if **any** of:
- N1 ends ADAMAST HOLDS, or INCONCLUSIVE twice (one repair allowed);
- N3 pooled fate AUC < 0.70 on the tool-using tasks;
- the three nodes together exceed $15.

### 5.5 Corrections to make in the repo (I did not edit anything)

| where | now | should say |
|---|---|---|
| [R 88], [S 125, 130–132] | AdaMAST enricher −1.28 pp [−2.82, −0.06], "slightly worse" | no effect where it acted: −0.22 [−1.19, +0.62] (n 90); the pooled deficit comes from mutations where it injected nothing |
| README / SCREENS, Luna HotpotQA arms | silent | the Luna HotpotQA AdaMAST taxonomy was `review_required` (κ 0.159) by AdaMAST's own gate |
| [S 677–680], [T 22], README P1 summary | "GEPA's proposer repairs a hard row one time in three" | "a failed outcome on a hard row flips one time in three; a plain re-run flips ≈ 17–30 % of them; the proposer's share is not measured (N2)" |
| [T 30], [S 853–854] | "better or equal every time, +1.67 pp" | four dependent comparisons against two baseline draws, each under one run-to-run sd |
| [T 33], [S 857–858] | "three consecutive nodes failed; the line stops" | the rules could not pass (A/A 10.9 %); the line stops because the sampler's ceiling is +0.01…+0.04 pp |

---

## 6. Limits of this review

- **Three fixed DSPy pipelines carry most of the evidence**; the tool-using tasks in [x7c] have 12–102 pairs each.
  AdaMAST's ground is agent trajectories. N3 exists for this reason.
- **[x2] is one seed of one task** (66 resolved rollouts); seeds 2–3 could not be joined safely. The 25 % lower
  bound is assignment-free, the per-code table is not.
- **The re-roll null [x3c] has 5 hard validation rows**, HotpotQA only; HoVer has no cache-off repeated reads.
  That is why N2 is a node and not a claim.
- **[x7] vs G6 is not a paired comparison** (different rows and runs). N1 makes it paired.
- **The fate predictor uses other optimizer runs of the same task.** That is its definition, and also its
  requirement: one earlier run, or the first quarter of this one.
- **Novelty is not checked against the literature.** From memory, and not opened with `orx paper`: item-response
  and anchor-point methods for cheap evaluation, training-dynamics maps of easy / ambiguous / hard examples,
  label-error and "unscorable item" audits of benchmarks, flaky-test research. Each covers one ingredient of
  Layer 1. The combination as a failure taxonomy for agentic systems, and the referee use, I have not seen; the
  main agent must run the `orx` retrieval loop before any novelty sentence is written. No citation in this report
  may enter a bibliography unverified.
- **Probabilities are judgment**, anchored on the intervals quoted; they are not computed.

---

## Appendix — scripts and outputs (`docs/fable-20261205-verdict/`)

| script → output | what it establishes |
|---|---|
| `x1_ps_inert.py` → `out/x1_ps_inert.txt` | PS0–PS5 re-derived; acted / inert split; inert-arm deficit; screen power |
| `x2_adamast_judge_lift.py` → `out/x2_adamast_judge_lift.txt` | AdaMAST judge on perfect vs imperfect rollouts; per-code lift; assignment-free bounds |
| `x3_p1_null.py`, `x3b_reread_cache_check.py` | saved same-parent re-reads are cache hits on HotpotQA / HoVer (invalid as a null; kept as a record) |
| `x3c_reroll_by_class.py` → `out/x3c_reroll_by_class.txt` | re-roll and break rates by map class (cache off) |
| `x3d_flaky_vs_program.py` → `out/x3d_flaky_vs_program.txt` | flaky share: within- vs between-program disagreement |
| `x4_rule_power.py` → `out/x4_rule_power.txt` | run-to-run sd; A/A pass rate of the DEV clause; P(REJECT / ADOPT) of the P5 rule |
| `x5_valsize.py` → `out/x5_valsize.txt` | honest selection on contested rows vs random subsets |
| `x6_sampler_expected.py` → `out/x6_sampler_expected.txt` | all-dead proposals in the baseline; ceiling of the sampler |
| `x7_fate_prediction.py` → `out/x7_fate_prediction.txt` | fate AUC and ε² from the carried map; comparison with G6 |
| `x7b_coldstart_transfer.py` → `out/x7b_coldstart_transfer.txt` | cold start, split-half reliability of the class, transfer GLM ↔ qwen3-14b |
| `x7c_agentic_tasks.py` → `out/x7c_agentic_tasks.txt` | the fate replay on BFCL, BIRD, GPQA, LCB, NatPlan, ToolHop |
| `x8_p1_records.py` | P1's local result holds aggregates only (per-proposal records are on the server) |
| `x0*.py` | structure peeks, no result |
