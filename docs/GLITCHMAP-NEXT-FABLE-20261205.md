# GLITCHMAP — where next, after round N (independent review, 2026-12-05)

Reviewer: Fable 5.2 (the author of `docs/GLITCHMAP-VERDICT-FABLE-20261205.md`). Read-only review of commit 2dc848e:
no model call, no money, no git operation, no server access, no credentials read. The only files written are this
report and the helper scripts in `docs/fable-20261205-next/` (`y*.py` → `out/y*.txt`).

Every number carries one of three marks:

- **[M yK]** measured by me, script `docs/fable-20261205-next/yK_*.py`, output `out/yK_*.txt`;
- **[P file]** quoted from a file of the repository (S = `docs/SCREENS.md`, R = `README.md`, V = the previous verdict);
- **[E]** estimate or judgment.

---

## 0. The answer on one screen

1. **Round N holds, and I reproduced it to the digit.** N1 and N3 re-derive exactly from `docs/round-n-data`
   [M y1, y2]. They also survive the two strongest objections I could test offline: matching the judged trace to the
   failing read, and giving AdaMAST its most generous partition (§1, §2.5).
2. **But the headline "history predicts which failures the optimizer will fix" is narrower than it reads.** The
   history rate predicts *a plain re-read of the unoptimized program* as well as it predicts the optimized program
   (AUC 0.86 / 0.85 against 0.87 / 0.85 on HoVer / IFBench) [M y1]. What was measured is **item difficulty**, which
   predicts every later outcome on the item. That is a known kind of regularity, not a new predictor, and a reviewer
   will say so in the first paragraph (§2.1).
3. **Two parts of the N1 rule had little or no power, and I wrote that rule.** (a) The ε² clause would have been
   lost even by a perfect failure detector: an oracle that knows whether the judged trace failed scores ε² 0.07–0.14
   against the tier's 0.32–0.72 [M y1]. To win it a code had to read the row's difficulty off one trace, which is
   not what a failure code is for. (b) Certification criterion (iv) is failed by that same oracle on all three
   tasks, and the ceiling of *any* row-level code above the tier is +0.06 to +0.14 ε² [M y4, y5].
   The informative parts of N1 are the pass-fire rate, the per-code lift and the test–retest κ. "0 codes certified"
   overstates: five codes do discriminate, one is specific and missed only on its interval at 7 fires (§2.4).
4. **The fate forecast is at its ceiling. The room to grow is elsewhere.** Three places, in order of value:
   - **A noise anatomy of prompt optimization**, which the saved data already contain and nobody has written down:
     35–58 % of the failures an optimizer appears to fix would also be "fixed" by re-reading the seed; 61–71 % of the
     optimizer's net gain falls on rows the seed already solves sometimes; a majority vote of the seed recovers none
     of it [M y6, y6b]. This is new in this repository and is the strongest paper material GLITCHMAP has.
   - **The referee's verdict on AdaMAST under a stronger judge.** One node, about $6. Today it is a result about a
     GLM judge.
   - **Instrumentation inside MORPHEN and RIDER-4D**, at $0, before MORPHEN's ARR deadline.
5. **Ceiling, honestly.** GLITCHMAP still raises no benchmark score and nothing in round N changes that. It is a
   measurement layer. Realistic outcome: a dissertation chapter (≈ 90 % [E]) plus a Findings-level or workshop paper
   (≈ 60–65 % [E]); a main-track ACL / ICML paper stays at ≈ 15–20 % [E].
6. **Recommended path, 2–3 weeks, hard cap $12 (plus $15 only on the owner's explicit approval):** corrections and
   instruments first ($0), then R2 "positive control" ($1), R1 "judge strength" ($6), S1 "seed re-read panel" ($3–5).
   Kill criterion and the branch that follows each verdict are in §6.

---

## 1. Round N re-derived

| claim in `docs/SCREENS.md`, round N | re-derived | mark |
|---|---|---|
| N1 ε² of fate on the history tier: 0.720 / 0.327 / 0.315 | 0.7196 / 0.3273 / 0.3152 | [M y1] |
| N1 ε² on AdaMAST's first code: 0.019 / 0.053 / 0.019 | 0.0185 / 0.0528 / 0.0190 | [M y1] |
| N1 difference, 95 % bootstrap over rows | +0.701 [+0.569, +0.777], +0.274 [+0.147, +0.348], +0.296 [+0.120, +0.365] | [M y1] |
| N1 AUC history rate / number of codes | 0.979 / 0.461, 0.868 / 0.437, 0.854 / 0.493 | [M y1] |
| N1 codes on passing rollouts, pooled | 164 of 360 = 45.6 % (41 / 112, 83 / 94, 40 / 154) | [M y1] |
| N3 pooled AUC history 0.844 [0.734, 0.927], AdaMAST 0.487, difference +0.357 [+0.191, +0.516] | identical | [M y2] |
| N3 codes on passing rollouts 98.8 % / 85.6 % | 85 of 86, 95 of 111 | [M y2] |
| N2 d(hard) +15.6 [9.9, 21.5] / +13.4 [9.0, 18.2]; re-read flip 17.6 / 13.0 % | **not re-derivable here**: `proposals.jsonl` of run 1992c0e7 is not in `docs/round-n-data` | [P S] |
| total $4.77 | $0.37 + $3.29 + $1.09 = $4.75 from the three headings | [P S] |

Checks that strengthen the result:

- **Matched traces.** In N1 the judged trace is one base read; the fate unit is a (row, run) whose *own* seed read
  failed. On 25 % / 27 % / 45 % of the fate rows the judged trace was a pass (28 of 113, 38 of 139, 35 of 77). On the
  rows whose judged trace failed, the difference is +0.686 [+0.536, +0.767], +0.227 [+0.090, +0.317],
  +0.202 [+0.040, +0.302]: the verdict stands on all three tasks [M y1].
- **AdaMAST's most generous partition.** With the full code set of read 1 instead of the first code, AdaMAST's ε²
  rises to 0.105 / 0.126 / 0.037; with the union of both reads to 0.106 / 0.179 / 0.039. The tier still wins on
  HotpotQA (+0.613 [+0.459, +0.691]) and IFBench (+0.276 [+0.078, +0.319]). On HoVer the interval touches zero
  (+0.148 [−0.027, +0.191]). The rule needs two of three, so the verdict stands [M y1]. A code set is close to a row
  identifier, so this partition borrows row variance; it is an upper bound for AdaMAST, not a fair estimate.
- **N3 on matched rows.** Restricted to the rows the fresh base program fails at least twice in three reads (28 rows,
  58 pairs): history 0.903 [0.784, 0.976], AdaMAST 0.460, difference +0.442 [+0.218, +0.642] [M y2]. N3 gets
  stronger, not weaker.
- **A second task model, free.** Inside the saved qwen3-14b runs (map and fates both from qwen): HotpotQA AUC 0.950
  [0.931, 0.966], ε² 0.626 (5 runs, 1,154 pairs); IFBench 0.859 [0.813, 0.895], ε² 0.346 (5 runs, 717 pairs)
  [M y3b]. The history result is not a GLM artefact. The AdaMAST side has no second model yet.
- **A second serving provider, free.** On the question-answering tasks a map built on one provider predicts the
  fates on another: AUC 0.81–0.93, correlation of row rates 0.86–0.92 [M y3b].
- **Tier thresholds.** Over the grid dead ≤ 0–10 % × hard ≤ 30–70 % the tier's ε² stays in 0.60–0.74 / 0.27–0.38 /
  0.26–0.33, and the thresholds N1 used are not the best cell on any task [M y1]. Not tuned.

---

## 2. Weak points a reviewer will attack

### 2.1 "Fate" is item difficulty: it predicts a re-read as well as an optimized program

The six fate runs of each task start from the same seed program, and their seed reads are independent (two runs
disagree on 12–21 % of rows, the same within a stand as across stands [M y6b]). So another run's seed read is a clean
re-read. Replace the outcome "this run's best program solves the row" by "another run's seed read solves it":

| | HotpotQA | HoVer | IFBench | mark |
|---|---|---|---|---|
| AUC of the history rate, outcome = best program solves | 0.979 | 0.868 | 0.854 | [M y1] |
| AUC of the history rate, outcome = **a re-read of the seed** solves | 0.875 [0.824, 0.918] | 0.859 [0.812, 0.895] | 0.853 [0.793, 0.907] | [M y1] |

On two of three tasks the two are the same number. The honest sentence is: *a row's solve rate over earlier programs
predicts any later outcome on that row.* What is specific to the optimizer is the **level**, not the ranking:

| seed-fail units, all 300 rows × 6 runs | best solves | a re-read solves | optimizer's share [95 %] | mark |
|---|---|---|---|---|
| HotpotQA dead / hard / easy | 1.5 / 39.7 / 95.3 % | 0.0 / 9.3 / 37.2 % | +1.5 / **+30.3 [+16.9, +43.2]** / **+58.1 [+50.1, +64.9]** pp | [M y6] |
| HoVer dead / hard / easy | 5.2 / 39.6 / 84.0 % | 0.9 / 10.5 / 50.6 % | +4.3 / **+29.1 [+22.2, +36.3]** / **+33.5 [+26.8, +40.1]** pp | [M y6] |
| IFBench dead / hard / easy | 3.7 / 32.8 / 79.1 % | 0.0 / 14.6 / 49.5 % | +3.7 / **+18.2 [+8.6, +27.2]** / **+29.6 [+18.0, +40.5]** pp | [M y6] |

So "the hard tier is the optimizer's ground" is not what the data say. The optimizer's share is as large or larger
on easy rows. The robust statement is about the **dead** tier: neither a re-read nor the optimizer moves it.

### 2.2 A trivial baseline gets most of the way on two of three tasks

| predictor of the same fate outcome | HotpotQA | HoVer | IFBench | mark |
|---|---|---|---|---|
| history rate (156 / 89 / 33 candidate reads per row [M y7]) | 0.979 | 0.868 | 0.854 | [M y1] |
| pass rate of the *seed* in the other five runs (five re-reads, no optimizer) | 0.741 | 0.767 | 0.774 | [M y1] |
| history minus five re-reads, AUC | +0.238 [+0.168, +0.296] | +0.101 [+0.058, +0.146] | +0.080 [+0.018, +0.145] | [M y1] |
| the same in ε² of three tiers | +0.470 [+0.332, +0.579] | +0.059 [−0.041, +0.159] | +0.068 [−0.059, +0.187] | [M y1] |
| pass rate of the *best programs* of the other five runs (five reads) | 0.967 | 0.855 | 0.817 | [M y1] |
| one more read of the base program | 0.604 | 0.595 | 0.567 | [M y1] |

Two readings, both true. Against the paper: on HoVer and IFBench, five re-reads of the unoptimized program give tiers
whose ε² cannot be told from the carried map's (the AUC gap is 0.08–0.10, lower bound above zero). For the product:
the forecast does not need an earlier run. Five
re-reads of the seed cost about $0.35–0.55 on HotpotQA [E, from $0.071 for the 1,261 task calls of one base harvest,
P `results/xm-20261130/ledger-summary.json`] and give AUC 0.74–0.77 from a cold start. Five reads of *optimized*
programs come within 0.04 of the whole history. How the forecast grows with the number m of earlier candidates, on the RIDER
store: HotpotQA 0.800 (m = 1), 0.916 (m = 4), 0.939 (m = 8), 0.957 (all 176); HoVer 0.709, 0.828, 0.863, 0.896;
ToolHop 0.607, 0.732, 0.755, 0.800 [M y3].

### 2.3 Much of the effect is the dead tier, most of all on tool-using tasks

| without the dead tier | HotpotQA | HoVer | IFBench | ToolHop + BFCL | mark |
|---|---|---|---|---|---|
| AUC of the history rate | 0.930 [0.882, 0.965] | 0.793 [0.734, 0.846] | 0.797 [0.716, 0.863] | **0.659 [0.454, 0.840]** | [M y1, y2] |
| tier minus AdaMAST, lower bound | +0.113 | **−0.017** | +0.036 | — | [M y1] |

On the question-answering tasks a real gradient remains inside the non-dead rows. On the tool-using tasks 38 of the
89 pairs have a history rate of at most 5 %, and on the 26 clusters that are never dead (46 pairs) the interval
contains 0.5. A replication needs about 75–100 non-dead clusters for a true 0.66 to clear 0.5 [M y4].

### 2.4 The MODE layer has no room, criterion (iv) cannot be passed, and "0 certified" overstates

- **Ceiling of any row-level code.** ε² of the fate outcome on the row's identity (each row its own group) is the
  most any code computed from the row or from one of its traces can explain. N1 units: 0.775 / 0.469 / 0.376. The
  tier already has 0.720 / 0.327 / 0.315, the rate in six bins 0.744 / 0.387 / 0.343. Room above the tier: +0.055
  [−0.005, +0.115], +0.142 [+0.062, +0.219], +0.061 [−0.037, +0.149]; above the six-bin rate about +0.03 to +0.08
  [M y5]. The remaining 22–62 % of the variance is between runs of the same row: nothing about the row explains it.
- **Criterion (iv) fails for an oracle.** A code equal to "the judged trace failed" adds −0.0006 [−0.0007, +0.0022],
  +0.0004 [−0.0022, +0.0266], +0.0189 [−0.0021, +0.0858] to the tier [M y4]. A gate that a perfect failure detector
  cannot pass is not a gate. It also means "no AdaMAST code adds information on top of the fate class" [P S] would
  be true of a perfect failure detector as well, so it says little about AdaMAST.
- **Criteria (i)–(iii) do have power, for stable codes.** A synthetic code with sensitivity 0.30 and pass-fire 0.02
  is certified 97 % of the time at 100 fails / 100 passes when its test–retest κ is about 0.87, and 51 % when κ is
  about 0.74; a null code at most 3 % [M y5]. At N1's size the κ bound is the bottleneck.
- **What AdaMAST's codes actually did** [P `docs/round-n-data/n1/*.result.json`]:

  | code | fires on fails / passes | lift [95 %] | pass-fire | κ [95 %] | misses |
  |---|---|---|---|---|---|
  | HotpotQA C.2 Irrelevant_Passage_Contamination | 7 / 0 | +0.081 [+0.030, +0.143] | 0.0 % | 0.85 [0.54, 1.0] | (iii), on the interval at 7 fires |
  | HoVer C.2 Evidence_Fidelity_Breach | 58 / 28 | +0.265 [+0.133, +0.390] | 29.8 % | 0.76 [0.66, 0.85] | (ii) |
  | IFBench A.9 Instruction_Noncompliance | 19 / 18 | +0.315 [+0.159, +0.470] | 11.7 % | 0.65 [0.50, 0.78] | (ii), (iii) |
  | IFBench A.8 | 16 / 26 | +0.195 [+0.033, +0.355] | 16.9 % | 0.61 | (ii), (iii) |
  | HoVer A.4 | 14 / 5 | +0.083 [+0.006, +0.165] | 5.3 % | 0.11 [−0.06, 0.29] | (ii) by 0.3 pp, (iii) |
  | IFBench A.7 (near miss, not counted) | 7 / 8 | +0.107 [−0.001, +0.224] | 5.2 % | 0.80 [0.60, 0.93] | (i) by 0.001, (ii) by 0.2 pp |

  Five codes (the first five rows) discriminate failures from passes with a lower bound above zero. One is fully
  specific. The row "0 of 9 / 0 of 16 / 0 of 18" [P R 47] is correct under the rule as written and misleading as a
  summary.
- **The partition N1 used is unstable.** Among traces coded in either read, the first code is the same in both reads
  in 64.5 % / 62.3 % / 46.9 % of cases; any-code κ 0.74 / 0.27 / 0.70 [M y1].

### 2.5 The judged trace and the fate unit do not match; on ToolHop they come from different serving set-ups

N1: 25–45 % of fate rows were judged on a passing trace (§1; the verdict survives). N3 is worse. Its traces are fresh
base reads on wafer/us with the proxy's settings; the fate runs were on open-inference fp4 with reasoning effort low
[P `experiments/screens/fatetools.py`, docstring].

| ToolHop | value | mark |
|---|---|---|
| seed pass rate in the saved runs / fresh base pass rate in N3 | **32.0 % / 57.3 %** | [M y2] |
| best program of the saved GEPA runs | 55.0 % | [M y3] |
| rows the saved seed fails in both saved runs; of them the fresh base passes 3 of 3 | 32; **9** | [M y2] |
| rows dead in the saved runs (≤ 5 % of 52 candidate reads); of them the fresh base passes ≥ 2 of 3 | 12; **5** | [M y2] |
| fate pairs on rows the fresh base mostly passes | 28 of 68 | [M y2] |
| AUC of the fresh base pass rate (three reads) for the saved fate, non-dead clusters, both tasks pooled | 0.208 [0.087, 0.376] | [M y2] |

Two consequences. First, AdaMAST in N3 was asked about failures it largely did not see (the matched-row analysis in
§1 repairs this). Second, and more important for the fate layer: **"dead" is a property of (item, model, serving
set-up), not of the item.** On ToolHop a change of provider and reasoning setting moved the *unoptimized* program
above the *optimized* one, and brought 5 of 12 dead rows back. `fate_of` must never label a row `defect` or
`structural` from one configuration. BFCL does not show the drift (0 of 3 dead rows pass fresh) [M y2].

### 2.6 N3 is small

46 (task, row) clusters. BFCL contributes 21 pairs on **10 rows**, 9 of them on 3 dead rows; its AdaMAST taxonomy
has 32 codes for 49 rows and was accepted at κ 1.00 on 6 subjects [M y2, P `docs/round-n-data/n3/bfcl-adamast/
manifest.json`]. ToolHop has two saved runs, so a row's rate comes from the 25–27 candidates of one other run.
Pooled AUC mixes two tasks; within-task concordance is 0.814 [0.686, 0.914], difference to AdaMAST +0.287
[+0.121, +0.467], so pooling did not create the result [M y2].

### 2.7 One model on the AdaMAST side, and it is a cheap one

Taxonomy and judge are GLM 5.3 Flash in N1 and N3. AdaMAST's paper uses frontier models. What this repository
already knows about judge strength:

- As a blind failure detector the GLM judge has AUC 0.555 / 0.525 / 0.711 (any code; HotpotQA / HoVer / IFBench) and
  0.528 / 0.550 on ToolHop / BFCL (number of codes) [M y1, y2]. IFBench shows real signal even with GLM.
- With Sonnet 5.5 as reflection model and judge the enricher still did nothing to a GEPA mutation on IFBench (+0.05
  [−1.25, +1.30], n 16) [P S, PS5]. That is a downstream result, not a validity result.
- No frontier-judge read of pass-fire exists. Until one does, the defensible sentence is "with GLM as taxonomy
  builder and judge".

### 2.8 "False-fire" is the wrong word

The frequent codes describe behaviour, not failure: ToolHop C.2 is `Memory_Answer_Bypassing_Evidence`, HoVer C.3 is
`Query_Mistargeting`, HotpotQA C.3 is `Unsupported_Answer_Statement` [P the taxonomy files]. A program can answer
from memory and be right. AdaMAST's authors will answer that a passing rollout can contain a process failure. The
claim that survives this is: **the codes are outcome-uninformative** (lift near zero, detector AUC 0.53–0.71), which
is why feeding them to an optimizer changed nothing (−0.22 pp [−1.19, +0.62], n 90 [P V §1.4]). Write "fires on
passing rollouts", never "false".

### 2.9 N2

- **The near miss is a coin flip.** With the reported effects as truth, the clause d(hard) ≥ 2 × d(dead) passes
  48 % of the time on HotpotQA (d(hard) − 2 d(dead) = −0.2 pp, se 3.8) [M y4 from P S]. The clause was mine and it
  was badly specified: it assumed dead rows are unfixable, and A1 had already shown that HotpotQA's dead rows are
  mostly gold-format defects an instruction can satisfy. The first two clauses pass with probability ≈ 1.
- **The repair is in-sample.** The child is scored on the same three rows its instruction was written from
  [P `experiments/screens/repair.py`]. "+13–16 pp beyond a re-read" is repair of the rows the proposer was shown.
  Transfer to other rows is not measured by N2, and G2 found passers gain little on 60 held-out rows [P S, G2].
- **Raw data are not archived** in the repository, unlike N1 and N3.
- The whole-run counterpart agrees with N2: a re-read fixes 9–15 % of hard-tier failures, the best program 33–40 %
  [M y6]. Two independent designs, the same picture.

### 2.10 The comparison was designed to be won

The rules were fixed before the runs, which is right. But the prior replays had already shown tier ε² 0.3–0.6 and
LM-mode ε² ≤ 0.12, and an AdaMAST pass-fire of 31 %. Together with §0.3(a), a reader may say N1 confirmed what was
known. The open branch was MERGE, and its gate included a criterion nothing can pass. This is the same class of
error as P1 without a null arm: I checked the rule's resolution, not whether a perfect competitor could win it.

### 2.11 Asymmetry of information

The tier uses 33–156 candidate reads per row [M y7]; AdaMAST reads one trace twice. That is the point of the tool, and it
is also why the comparison is not symmetric. The fair framing is cost: what does each signal cost per row, and what
does it buy. History is free only where runs already exist; from a cold start it is five reads (§2.2).

---

## 3. What this review found that round N did not

| finding | number | mark |
|---|---|---|
| **Re-read share of apparent fixes.** Of the failures a single-read comparison counts as "fixed by the optimizer", the share a re-read of the seed also fixes | HotpotQA 0.35 [0.29, 0.43], HoVer 0.47 [0.41, 0.53], IFBench 0.58 [0.48, 0.70] | [M y6] |
| **The optimized program is more stable than the seed.** On rows the seed passes: the best program fails 2.7 / 8.3 / 3.3 %, a re-read of the seed fails 12.2 / 20.2 / 7.7 % | — | [M y6] |
| **Stabilization share.** Share of the net gain (best − seed) on rows the seed solves in 1–5 of its 6 reads | 61.0 % [49.9, 72.3] / 71.3 % [61.9, 80.5] / 71.3 % [55.9, 87.3] of the gain, on 33.3 % / 45.3 % / 26.7 % of the rows | [M y6b] |
| Single-read failure labels that a re-read of the same program reverses | 17.0 % / 21.0 % / 30.3 % of seed failures | [M y6] |
| Rows the seed never solves (0 of 6): share of the gain; solved by at least one best program | 40.5 % / 32.1 % / 34.3 %; 31 of 79, 43 of 81, 18 of 27 | [M y6b] |
| **Voting does not substitute.** Pass / fail majority of 5 seed reads, plug-in | 58.9 vs 58.2 %, 51.3 vs 51.1 %, 80.5 vs 79.7 %; the optimizer reaches 76.7 / 68.9 / 87.6 % | [M y6b] |
| Net gain by history tier, mean of 12 tasks | dead 11.6 % of rows, 9.9 % of the gain; hard 19.8 %, 34.1 %; easy 68.6 %, 56.1 % | [M y3] |
| The rate → P(fixed) curve is not portable | at rate 0.25–0.5: 58–69 % on the QA tasks, 17 % on LCB, 29 % on LiveBench | [M y3] |
| Serving drift on a tool task | §2.5 | [M y2] |

Read together: **a reflective prompt optimizer mostly makes the program do reliably what it could already do
sometimes.** About two thirds of GEPA's gain on these three tasks is stabilization of rows that are flaky for the
seed, one third is rows the seed never solves, and a third to a half of the per-row "fixed" labels from single reads
are what a re-read alone would also produce. Limits: three tasks, one task model, six runs; with six reads a row
with a 10 % pass rate lands in "never" half the time, so the stabilization share is, if anything, understated.

This matters beyond GLITCHMAP: every failure taxonomy, AdaMAST's and GLITCHMAP's own induced modes, is built on
single-read failure labels, and 17–30 % of those labels are reversed by a re-read of the same program.

---

## 4. Is there room to grow? Updated probabilities

**As a method that raises scores: no.** Nothing in round N changes §2 of the previous verdict. The fixability
sampler's ceiling stays +0.01 to +0.04 pp [P V §1.1]; voting gains nothing (§3); the fate forecast is within
0.03–0.08 ε² of what any row-level signal can reach (§2.4). **Do not spend on a better predictor or a MODE layer
for fate.**

**As a measurement layer: yes, in three specific places** (§5: D1, D2, D3).

| question | previous verdict [P V §2, §3e, §4] | now [E] | evidence that moved it |
|---|---|---|---|
| An agreement-accepted taxonomy is outcome-uninformative, GLM judge | 75 % | **measured**, 5 of 5 tasks | N1, N3 |
| The same with a stronger judge and taxonomy builder | not asked | **≈ 50 %** | IFBench detector AUC 0.71 with GLM already; five discriminating codes |
| History beats named codes on fate, QA pipelines | 70 % | **measured**, 3 of 3; survives matching | §1 |
| The same on tool-using tasks | 55 % | holds by rule; **≈ 60 %** that it holds beyond the dead tier at adequate n | §2.3 |
| Fate is optimizer-specific, more than item difficulty | assumed | **≈ 10 %** — measured against | §2.1 |
| A named code can add to the history on fate | part of the design | **≈ 5 %**: the ceiling leaves +0.03 to +0.14 ε² | §2.4 |
| A taxonomy's codes pass (i)–(iii) with a strong judge (MERGE) | not separated | ≈ 30 % | HotpotQA C.2; power in y5 |
| Noise / defect / capability separation | 80 % | noise **≈ 90 %** (N2 and y6 agree); defect vs capability **≈ 65 %** (needs a second configuration) | §2.5, §2.9 |
| Beating AdaMAST downstream | 10–15 % | 10 %, not attempted, still not recommended | — |
| Main-track ACL / ICML paper | ≈ 15 % | **≈ 15–20 %** | larger evidence, but the novel-looking part turned out to be difficulty |
| Chapter plus a Findings-level or workshop paper | 40–50 % | **≈ 60–65 %** | position held; the noise anatomy is a second leg |
| Dissertation chapter | — | ≈ 90 % | — |
| Permanent instrument in RIDER-4D / MORPHEN | high | ≈ 90 % | — |

---

## 5. Directions, ranked

| # | direction | what it would show | cost [E] | P(success) [E] | buys |
|---|---|---|---|---|---|
| **D1** | Noise anatomy of reflective prompt optimization | how much of "what the optimizer fixed" is re-read; stabilization share; ceiling per task | $3–5 (S1) | 65 % that it replicates pooled over the other tasks | the paper's second leg; chapter core; a mechanism figure for MORPHEN |
| **D2** | The referee under a stronger judge, with a positive control | whether the AdaMAST result is about agreement gates or about GLM | $7 (R2 + R1) | 50 / 30 / 20 % independent / dependent / mixed; both ends usable | decides the paper's centre; makes the referee credible |
| **D3** | Instruments in MORPHEN and RIDER-4D | rule-power check, re-read floor, drift check, gain anatomy | $0 | 90 % | protects the ACL submission; saves the next $25 mistake |
| D4 | Tool-using tasks at adequate n | N3 with ≈ 100 non-dead clusters | $2–3 (R5) | 65 % | closes §2.3 and §2.6; only if a paper is written |
| D5 | Frontier judge | D2 with a Sonnet-class model on one or two tasks | $6–15 (R6) | as D2 | closes §2.7 for a paper; needs the owner's approval |
| D6 | Public annotated corpora through the referee | lift and pass-fire of expert or frontier-judged codes on other people's traces | $0 model | 40 % that usable data exist | removes the "your judge" objection for free |
| D7 | Release the outcome matrices as a resource | 67 runs × 12 benchmarks × candidates × rows, with re-reads | $0 | 70 % | a resource contribution; small |

### D1 — the noise anatomy (new; recommended)

Hypothesis: the three findings of §3 are properties of reflective prompt optimization with a cheap task model, not
of three tasks. The six-run design that produced them exists only for HotpotQA, HoVer and IFBench. Elsewhere the
saved RIDER seeds are partly cache copies (seed vectors of two runs differ on 0 % of rows for some pairs [M y3]), so
there is no re-read null.

**Node S1 — seed re-read panel** (measurement node; child of N2).

- Data: the saved seed program and the saved best GEPA program of each RIDER task with at least two saved GLM runs
  (AIME, LiveBench, PUPA, BIRD, GPQA, LCB, NatPlan, ToolHop, BFCL), PARETO rows only. TEST stays sealed.
- Arms: seed × 6 fresh reads (the binning of y6b needs six), best × 4 fresh reads, cache off, current provider. No
  optimization is run: this is an evaluation of saved programs, not a re-run of an experiment.
- Statistics, as y6 / y6b: re-read share of apparent fixes; stabilization share; optimizer's share by tier; per-task
  re-read standard deviation of the mean; drift = fresh seed mean minus saved seed mean.
- Decision rule, **pooled** over the tasks whose net gain (best − seed) has a lower bound above zero, bootstrap over
  (task, row): **GENERAL** iff the pooled stabilization share has a lower bound above 40 % and the pooled re-read
  share of apparent fixes a lower bound above 20 %. **NOT GENERAL** iff the stabilization share has an upper bound
  below 40 %. Otherwise MIXED. Per-task values are reported, not gated. Fewer than four tasks with a positive net
  gain → NO ANSWER. A task whose fresh seed mean differs from its saved mean by more than 3 re-read standard errors
  is flagged DRIFT and its saved anchors are marked not comparable (this is RIDER-4D's use of the node).
- Rule-power: a per-task gate would not work. On the three tasks where the answer is known, subsampled to 60 rows
  and four reads, the share's point estimate is biased down (median 49–66 % against 61–71 % at six reads) and 95 %
  of draws span [27, 79], [34, 86] and [27, 117] [M y6b]. Pooled over ≈ 600 rows with six seed reads the half-width is about ± 10 pp
  [E, from ± 9–16 pp at 300 rows, M y6b], so a true 60 % clears the 40 % line and a true 35 % does not. A/A: two
  reads of one program have a net gain of zero in expectation, which the first clause excludes.
- Cost: $0.071 for the 1,261 task calls of one QA base harvest [P ledger]; N3 harvested 297 tool rollouts inside
  $1.09 [P S]. ≈ 600 rows × 10 reads ≈ $3–5 [E]. 48 workers suffice; no node needs an optimizer.
- Buys: the replication the paper needs; the cold-start fate tiers for every task; the re-read floor MORPHEN's
  per-benchmark claims are compared against; the drift flags.

### D2 — the referee under a stronger judge

**Node R2 — positive control** (run first; sibling of N1). Does the referee ever say yes?

- Data: the 600 N1 traces, scores known.
- Arms: (a) the deterministic signatures GLITCHMAP already certified in G5 / G5r, executed on these traces, $0;
  (b) the stock AdaMAST judge with the metric's feedback appended to the trace (a score-aware judge), GLM, two
  reads; (c) a fixed hand taxonomy judged the same way (MAST's list, if the main agent verifies its text with
  `orx paper`; otherwise skip the arm).
- Decision rule, criteria (i)–(iii) only, codes with at least 8 fires: **CALIBRATED** iff at least one code of arm
  (a) or (b) is certified on at least 2 of 3 tasks. **TOO STRICT** otherwise: change (ii) to "upper bound of
  pass-fire ≤ 10 %" and (iii) to "κ ≥ 0.6 point, lower bound ≥ 0.4", once, before any other node reports a
  certification count. Criterion (iv) is reported, never gated.
- Rule-power: a real code with sensitivity 0.30, pass-fire 0.02, κ 0.87 passes 97 % (88 % at IFBench's 44 fails); a
  null code ≤ 3 % [M y5]. With about 15 codes per task the chance of one false certification on two of three tasks
  is about 5 % [E from y5].
- Cost: 1,200–2,400 GLM judge calls at N1's rate ($0.37 per 1,200 [P S]) ≈ **$0.4–0.8**.

**Node R1 — judge strength** (child of N1).

- Data: the same 600 N1 traces and the 297 N3 traces. No task-model call. Fates as saved.
- Arms: A0 GLM taxonomy + GLM judge (N1, reused, not re-run); A1 GLM taxonomy + strong judge; A2 strong-model
  taxonomy + strong judge. "Strong" is the owner's choice between the strongest model allowed under the current key
  and GPT-6 Luna, which this repository has used before. Luna-built AdaMAST taxonomies already exist for the three
  QA tasks (HoVer and IFBench accepted, HotpotQA `review_required`, used as returned and reported) [P
  `results/xm-luna-20261202/tax/*/adamast/manifest.json`].
- Two judge reads per trace.
- Decision rule, on arm A2, checked in this order:
  - **JUDGE-DEPENDENT** iff pooled pass-fire < 15 %, or at least one code with ≥ 8 fires passes (i)–(iii) on at
    least 2 of the 5 tasks.
  - **JUDGE-INDEPENDENT** iff pooled pass-fire ≥ 15 % with a bootstrap lower bound ≥ 10 %, the any-code detector AUC
    is below 0.70 on at least 3 of 5 tasks, and no code is certified on more than one task.
  - **MIXED** otherwise, reported per task.
  - The fate ε² is reported and is **not** in the rule: a perfect failure detector loses it (§0.3).
- Rule-power: at 360 passing traces the pooled rate has se 1.9 pp; a true 20 % passes the 15 % line 99 % of the
  time, a true 10 % never [M y4]. Certification as in R2.
- Cost: Luna judge calls cost $0.0009–0.0013 each, Luna AdaMAST generation $0.13–0.20 per task [P
  `results/xm-luna-20261202/ledger-summary.json`]. QA: 600 × 2 reads × 2 arms = 2,400 calls ≈ $2.2–3.1. Tool tasks:
  1,188 calls on longer traces ≈ $2–3, two generations ≈ $0.4. **≈ $6, cap $8** [E].
- What follows: JUDGE-INDEPENDENT → the paper's centre is "agreement is not validity", and R6 is worth asking the
  owner for. JUDGE-DEPENDENT → the README's AdaMAST rows get "with a GLM judge", the referee becomes "a test that
  passes good judges and fails weak ones" (a better tool story), and the paper's centre moves to D1.

### D3 — instruments, $0

1. **Rule-power check as a function** (`x4_rule_power.py` of the previous review is the prototype): given a rule and
   the measured run-to-run and re-read standard deviations, return the A/A pass probability and the power at a
   stated effect. Add to it the test this review shows was missing twice: **can an oracle competitor win the rule,
   and can a null competitor pass it?** Require its output in the plan of every node in the three projects.
2. **Gain anatomy for MORPHEN** (before 2027-01-04): where MORPHEN's gain over GEPA sits — rows the seed never
   solves, rows flaky for the seed, regressions — from saved per-item matrices plus S1's re-reads. It answers "new
   capability or stabilization?" with one figure.
3. **Drift check before any cross-provider comparison**: two fresh reads of the seed against the saved map. The
   ToolHop case (§2.5) is the reason.
4. **Cold-start tiers**: a helper that builds tiers from k re-reads of one program, so the fate card works on the
   first run of a task.

### D4–D7, briefly

- **R5 — tool-using tasks at adequate n** (child of N3). Add BIRD, LCB, GPQA and NatPlan (2–3 saved GLM runs each
  [P V, x7c]); stock AdaMAST generation and judge on three fresh base reads per row. Primary analysis fixed in
  advance: rows the fresh base fails at least twice in three reads. Rule: **HOLDS AT N** iff the pooled difference
  AUC(history) − AUC(AdaMAST) on matched rows has a lower bound above 0 **and** the history AUC without the dead
  tier has a lower bound above 0.5. Power: about 100 non-dead clusters give a half-width of 0.09 [M y4]. Cost: N3
  was $1.09 for two tasks [P S], so ≈ $2–3. Run only after R1, and only if a paper is written.
- **R6 — frontier judge.** Sonnet 5.5 costs $2 per million input tokens here and one AdaMAST generation cost $5.23
  [P S, PS5]; a judge call reads about 5,800 tokens [P `results/xm-20261130/ledger-summary.json`: 1,195,434 tokens
  in 207 calls]. IFBench with the PS5 taxonomy, 200 traces × 2 reads ≈ $6; adding HotpotQA with a new taxonomy and
  one read plus a 60-trace re-read ≈ $9 more [E]. Same rule as R1. Cap $15, outside the main cap; the owner decides.
- **D6 — public corpora.** If a public set holds traces with failure codes from its authors' own judge or from
  experts *and* task outcomes, `glitchmap.referee` runs on it without one model call. The main agent has to verify
  that such data exist and what their licence allows before anything is planned on it.
- **D7 — resource release.** Low effort, small credit; do it with the paper, not before.

### Drop

| drop | reason | mark |
|---|---|---|
| Any optimizer consumer (sampler, evaluator policy, diagnosis text, a new gate) | unchanged from the previous verdict; N2's repair is in-sample | [P V §5.2] |
| Flaky routing by voting or retries (previous D3) | a majority of five seed reads gains +0.2 to +0.8 pp where the optimizer gains +8 to +18 | [M y6b] |
| A better fate predictor, a MODE layer for fate, criterion (iv) as a gate | the row ceiling leaves +0.03 to +0.08 ε² | [M y5] |
| "The hard tier is the optimizer's ground" as a claim | the optimizer's share is as large on easy rows | [M y6] |
| Re-running N2 to clear the 0.16 pp | the clause is a coin flip at the observed effects | [M y4] |
| More GLM-judged AdaMAST comparisons before R1 | they cannot answer §2.7 | — |
| Beating AdaMAST downstream; the live plugin; further one-seed whole-run comparisons | unchanged | [P V §4] |
| Parked, not dropped: showing the proposer the same program's passing and failing trace on a flaky row | it is one more diagnosis-in-reflection variant; the screen needs ≥ 330 mutations per cell to see +1 pp [P V §1.4] | — |

---

## 6. Paper plan and the recommended path

### 6.1 Venue and track

- **ACL 2027 through the 2027-01-04 ARR cycle: no.** That slot is MORPHEN's, and GLITCHMAP misses R1, R2, S1 and
  the literature check.
- **Realistic:** the dissertation chapter now; then a Findings-level submission through a later ARR cycle, in an
  evaluation or analysis track, or a workshop paper on agents or evaluation as a first outing [E].
- **ICML main track: no.** There is no method that improves a number.

### 6.2 The claim, in one sentence (the centre depends on R1)

- If R1 ends JUDGE-INDEPENDENT: *"A failure taxonomy accepted by annotator agreement can be blind to outcomes — its
  codes fire as often on successes as on failures — and a three-number referee (lift, pass-fire, test–retest)
  exposes this for any taxonomy; meanwhile 17–30 % of the single-read failure labels such taxonomies are built on
  are reversed by a re-read."*
- If R1 ends JUDGE-DEPENDENT or MIXED: *"About a third to a half of what a reflective prompt optimizer appears to fix
  is re-read noise, and about two thirds of its real gain is stabilization of items the seed program already solves
  sometimes; an item's outcome history measures both at no model cost, and separates the items no program moves."*

Either way the history tier enters as **the difficulty baseline any failure code must beat**, not as a new predictor.

### 6.3 Minimum evidence still missing

1. R2 (the referee can say yes) and R1 (judge strength).
2. S1 (the anatomy on more than three tasks, with a re-read null).
3. The baseline table of §2.2 in the paper itself, so the reviewer does not have to ask.
4. For a venue above a workshop: R5 or D6, and R6 on at least one task.
5. N2's `proposals.jsonl` in `docs/round-n-data/n2`, and the in-sample caveat in the text.
6. A1's defect labels checked by a second annotator or by a second configuration (§2.5 shows why one is not enough).

### 6.4 Before writing: the literature check (main agent, `orx`, nothing below is verified)

I assert no novelty and cite nothing. Areas and queries to run with `orx discover` and open with `orx paper`:

| area | queries |
|---|---|
| AdaMAST and MAST themselves: what outcome validation and what data they publish | "AdaMAST adaptive failure taxonomy agents"; "MAST multi-agent system failure taxonomy"; "why do multi-agent LLM systems fail" |
| Failure attribution and trace diagnosis for agents | "automated failure attribution LLM multi-agent"; "agent trajectory error analysis LLM judge" |
| Validity of LLM judges and annotation schemes | "LLM-as-a-judge validity agreement versus accuracy"; "inter-annotator agreement is not validity"; "construct validity LLM evaluation" |
| Item difficulty as a predictor | "item response theory LLM evaluation"; "instance difficulty prediction language models"; "dataset cartography training dynamics"; "anchor points efficient benchmark evaluation" |
| Unscorable items and benchmark ceilings | "HotpotQA annotation errors"; "benchmark label errors LLM evaluation ceiling" |
| Noise in prompt optimization and in LLM evaluation | "prompt optimization variance random seeds"; "run-to-run variance LLM evaluation nondeterminism"; "statistical significance LLM benchmark comparisons"; "winner's curse minibatch evaluation prompt optimization" |
| What prompt optimization changes | "prompt optimization consistency stability"; "self-consistency versus prompt optimization"; "GEPA reflective prompt evolution analysis"; "MIPROv2 analysis" |
| Serving drift | "same model different API providers accuracy"; "quantization inference provider benchmark differences" |

Two outcomes of this check change the plan: if the re-read share and the stabilization share of prompt optimization
are already published, D1 becomes a replication section; if an outcome-validity test of failure taxonomies exists,
the referee becomes an application of it.

### 6.5 One path for the next 2–3 weeks

| when | what | cost |
|---|---|---|
| days 1–3 | the corrections of §7; archive N2's raw data; D3.1 (rule-power check with the oracle and null tests) and D3.3 (drift check) | $0 |
| days 1–7 | the literature check of §6.4 and the data check for D6 | $0 |
| days 3–5 | **R2** positive control | ≈ $1 |
| days 5–8 | **R1** judge strength | ≈ $6, cap $8 |
| days 6–12 | **S1** seed re-read panel; then D3.2, the gain anatomy for MORPHEN, from its output | ≈ $3–5 |
| days 12–18 | chapter draft; the paper's centre chosen by R1's verdict; R5 only if a paper is written and the literature check leaves room | $0 (+ $2–3) |
| any time | R6, only if the owner approves a non-GLM judge | $6–15, outside the cap |

**Dollar cap: $12** for R2 + R1 + S1. R5 fits inside it only if R1 and S1 come in at their lower estimates. With R6
approved, the hard total is $27.

**Kill criterion.** Freeze GLITCHMAP as an instrumentation library and a dissertation chapter, with no further node
and no separate paper, if any of:

- R2 ends TOO STRICT a second time, after the one recalibration (the referee cannot say yes);
- R1 ends JUDGE-DEPENDENT **and** S1 ends TASK-SPECIFIC (neither leg carries a paper);
- the literature check finds both legs published in the same setting;
- the three nodes together exceed $12.

Nothing in this path competes with MORPHEN for the January deadline: every paid node is an evaluation of saved
programs or a re-judging of saved traces, none is an optimization run, and S1's output feeds MORPHEN's analysis.

---

## 7. Corrections to make in the repository (I edited nothing)

| where | now | should say |
|---|---|---|
| [R 10], [R 44], `fate.py` docstring, [S 1052] | history "predicts 'the optimizer will fix this failure'" | the history rate predicts any later read of the row, a re-read of the seed as well as an optimized program (AUC 0.85–0.88 against 0.85–0.98); the optimizer's share is +18 to +58 pp on non-dead rows and +1 to +4 pp on dead ones |
| [R 47] | "AdaMAST codes that pass outcome certification: 0 of 9 / 0 of 16 / 0 of 18" | criterion (iv) is failed even by an oracle failure detector, so it is no gate; under (i)–(iii) five codes discriminate and HotpotQA C.2 misses only on its interval at 7 fires |
| `referee.py`, `certified` | (iv) is part of certification when fates are given | (iv) reported, not gated; a minimum number of fires; state the power of (i)–(iii) at the sample size |
| [S 919], [S 941], `referee.py` field `false_fire` | "false-fire" | "fires on passing rollouts" (the README row already says so); the frequent codes describe behaviour, not failure |
| [S 1017–1040], [R 57–60], [R 64–65] | N3 HOLDS, 46 items | add: judged traces come from another serving set-up (ToolHop base 57.3 % fresh, 32.0 % saved); on matched rows 0.903 against 0.460; without the dead tier 0.66 [0.45, 0.84]; BFCL is 10 rows |
| `fate.py` `LEVERS["flaky"]` | "sample more: voting, retries, …" | "read more than once before accepting a candidate or counting a fix"; a majority vote of the seed gains under 1 pp |
| `fate.py`, `defect` / `structural` | from one map, or a second model | never from one serving configuration: 5 of 12 ToolHop dead rows pass under another |
| [S 999], [S 1047] | "missed by 0.16 pp" | the third clause passes 48 % of the time at the observed effects; the repair is measured on the rows the instruction was written from |
| `docs/round-n-data` | N1, N3 | add N2's `proposals.jsonl` |
| [R 39], [S 1042] | $4.77 | the three headings sum to $4.75 |

---

## 8. Limits of this review

- **N2 could not be re-derived**; its numbers are quoted.
- **The anatomy of §3 rests on three tasks, one task model and six runs per task**, four of which used Luna as the
  reflection model. S1 exists for this reason.
- **The re-read null is another run's seed read**, on the same provider family within a stand; seed disagreement is
  the same within and across stands (0.147 / 0.138, 0.212 / 0.201, 0.124 / 0.122) [M y6b], so I treat it as re-read
  noise, but it is not a same-minute re-read.
- **"Majority vote gains nothing" is a plug-in on pass / fail**, a lower bound on answer-level plurality voting.
- **The row-identity ceiling is in-sample** and uses 2–6 units per row; it is a ceiling for row-level codes, not for
  a code computed on the failing trace of each run separately. N1's codes were row-level.
- **Cost estimates for a non-GLM judge** come from this repository's own ledgers for Luna and Sonnet 5.5; a
  different strong model will cost differently.
- **Novelty is not checked.** §6.4 lists what to run. No citation in this report may enter a bibliography.
- **Probabilities are judgment**, anchored on the intervals quoted.

---

## Appendix — scripts and outputs (`docs/fable-20261205-next/`)

| script → output | what it establishes |
|---|---|
| `y1_n1_rederive.py` → `out/y1_n1_rederive.txt` | N1 reproduced; matched traces; without the dead tier; AdaMAST's best partitions; re-read baselines; the null outcome; threshold sensitivity; test–retest |
| `y2_n3_rederive.py` → `out/y2_n3_rederive.txt` | N3 reproduced; rows per task; within-task concordance; without the dead tier; the fresh-read baseline; serving mismatch on ToolHop; matched rows |
| `y3_history_anatomy.py` → `out/y3_history_anatomy.txt` | gain by tier on 12 tasks; AUC against the number of earlier candidates; calibration bins |
| `y3b_other_model_provider.py` → `out/y3b_other_model_provider.txt` | fate inside qwen3-14b; maps across serving providers |
| `y4_rule_power.py` → `out/y4_rule_power.txt` | criterion (iv) against an oracle; the pooled pass-fire clause; N2's third clause; clusters needed on tool tasks |
| `y5_mode_ceiling.py` → `out/y5_mode_ceiling.txt` | row-identity ceiling above the tier; power of certification (i)–(iii) |
| `y6_noise_share.py` → `out/y6_noise_share.txt` | optimizer's share and re-read share by tier, fixes and regressions |
| `y6b_stabilization.py` → `out/y6b_stabilization.txt` | net gain by the seed's own reliability; majority-vote plug-in; seed disagreement within and across stands; the share at 60 rows and four reads |
| `y7_history_size.py` → `out/y7_history_size.txt` | candidate reads per row behind N1's tier |

`y1` takes about 20 minutes (pure-Python AUC in 2,000 bootstrap resamples); the others run in seconds to a minute.
