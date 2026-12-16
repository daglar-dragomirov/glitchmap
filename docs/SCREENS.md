# GLITCHMAP screens — log

Append-only record of the orx iterations (project `glitchmap`, id `d1396446-4d10-4a0c-afe8-798cc6fe8ca7`, fixed
command `sh experiments/screens/run.sh`). Each node differs only by its committed `experiments/screens/node.json` and
code; the result block of every run is quoted from its log.

**Why screens and not whole GEPA runs.** In the GPT-6 Luna run (`results/xm-luna-20261202/`) two HoVer arms that
injected nothing — plain GEPA re-runs in effect — scored 65.3 and 63.7 against 70.3 for the GEPA arm, with per-item
intervals that exclude zero. Run-to-run variance of a single GEPA optimization is several points, so one-seed
whole-run comparisons cannot rank diagnostic methods. The proposal screen (PS, `experiments/screens/ps.py`) removes
that chain: same parent, same minibatch traces, the arms differ only in what the reflection LM is shown; every child
is scored on the same PARETO items; `plain_b` (a second plain sample) gives the null.

Common setting unless a node says otherwise: task model GLM 5.3 Flash on `wafer/us`, GPT-6 Luna (effort medium) as
reflection LM and judge, the Luna taxonomies of `results/xm-luna-20261202/`, parents from that run's GEPA arm,
HotpotQA and IFBench, gain = child − parent on 60 PARETO items, 95 % bootstrap over mutations.

## PS0 — baseline (node 71010c99, run cb16d7fd, commit 35b4a74), 2026-12-02 02:05–03:05

6 parents × 3 minibatches = 18 mutations per benchmark; $2.15, 47.8 min.

| gain over parent, pp | HotpotQA | IFBench |
|---|---|---|
| plain | +2.22 [−1.48, +5.37] | +1.76 [+0.09, +3.33] |
| plain_b (null) | +0.56 [−4.17, +4.63] | +2.08 [+0.32, +3.61] |
| AdaMAST enricher | +0.46 [−6.76, +5.46] (4 / 18 enriched) | +2.18 [+0.19, +4.07] (18 / 18) |
| GLITCHMAP frozen | −0.19 [−5.09, +3.89] (4 / 18) | +1.48 [−0.79, +3.56] (10 / 18) |
| plain_b − plain | −1.67 [−5.19, +1.48] | +0.32 [−1.16, +2.08] |
| AdaMAST − plain | −1.76 [−8.98, +2.69] | +0.42 [−1.39, +2.04] |
| GLITCHMAP − plain | −2.41 [−6.20, +0.37] | −0.28 [−1.57, +1.02] |

Reading: no enricher makes a mutation better than plain reflection; every difference is inside the plain-vs-plain
null. A failure-mode label adds nothing a strong reflection LM does not already read off three traces with their
feedback. Next: give the reflection what three traces cannot show (PS1).

## PS1 — evidence beyond the minibatch (node d6d4e9ba, run 8797b956, commit 5bc2f45), started 2026-12-02 03:25

Arms: plain, plain_b, glitchmap (as PS0), glitchmap_bank (+3 earlier failed examples of the same component where the
planned mode fired, with the mode named), plain_bank (+3 random earlier failed examples, no mode texts: the
more-examples control). 8 parents × 3 minibatches. Decision: glitchmap_bank − plain_bank > 0 where enriched.

Result (54.8 min, $3.47), 24 mutations per benchmark:

| difference to plain, pp | HotpotQA | IFBench |
|---|---|---|
| plain_b (null) | +0.42 [−2.01, +2.71] | +0.03 [−1.25, +1.22] |
| glitchmap, all / enriched only | −1.46 [−4.58, +1.11] / +0.95 [−5.00, +5.48] (n 7) | +0.62 [−0.35, +1.67] / **+1.47 [+0.19, +2.76] (n 13)** |
| glitchmap_bank, all / enriched | +0.97 [−0.76, +2.85] / +1.30 [−0.37, +2.96] (n 9) | +0.62 [−0.83, +1.98] / +0.13 [−1.67, +1.73] (n 13) |
| plain_bank, all / enriched | +1.32 [−0.97, +3.47] / +1.42 [−1.17, +3.83] (n 20) | −0.21 [−1.46, +1.08] / −0.08 [−1.44, +1.29] (n 22) |

Reading: earlier examples of the planned mode are no better than random earlier failures (HotpotQA: both about +1,
inside the null; IFBench: the bank removes the small gain of the mode texts). The hypothesis of PS1 is not supported.
One weak signal: GLITCHMAP's mode texts on IFBench, where they were given (+1.47, n 13). Post hoc on PS0's saved
scores the same comparison is +0.42 [−0.67, +1.50] (n 10): pooled about +1 pp per mutation, not established. Next
(PS2): the lever may be where GEPA mutates rather than what it reads.

## PS2 — component targeting (node ffc74d22, run 7355e658, commit 6a64198), started 2026-12-02 04:45

GEPA rewrites components round-robin; GLITCHMAP knows which component its certified modes blame
(`GlitchmapEnricher.choose_component`, one judge pass shared with the enrichment). Arms: plain, plain_b, glitchmap
(frozen; replication of the IFBench signal on fresh parents), glitchmap_target (the planned mode's component, with
mode texts), target_only (same choice, no texts). Seed 1: new parents and minibatches. Child of PS1.

Result (61.6 min, $3.51), 24 mutations per benchmark:

| difference to plain, pp (all / where the arm acted) | HotpotQA | IFBench |
|---|---|---|
| plain_b (null) | −1.11 [−3.54, +1.67] | −0.80 [−2.19, +0.63] |
| glitchmap | −1.04 / −0.00 (n 3) | −0.45 / +0.36 [−1.55, +2.50] (n 14) |
| glitchmap_target (8 / 7 retargeted) | −0.90 / +2.88 [−0.76, +7.88] (n 11) | −0.14 / +0.44 [−1.47, +2.55] (n 17) |
| target_only | −1.11 / −1.87 [−5.83, +1.46] (n 8) | −1.18 / **−2.08 [−4.31, −0.14] (n 6)** |

Reading: choosing the component from the planned mode does not help; without the mode texts it hurts on IFBench
(GLITCHMAP picks the wrong step more often than round-robin does). The IFBench mode-text signal of PS1 does not
replicate on fresh parents (+0.36, n 14); over PS0–PS2 it is about +0.7 pp per mutation, inside the null. With a
strong reflection LM, no form of diagnosis tried (labels, earlier examples, component choice) improves a mutation.

## PS3 — weak reflection LM (node ac4b7941, run 626b3c38, commit 2b0d228), started 2026-12-02 06:10

GLM 5.3 Flash rewrites (the RIDER-4D setting), GPT-6 Luna judges with its taxonomies. Arms: plain, plain_b, adamast,
glitchmap (frozen). Seed 2. Child of PS2. Hypothesis: diagnosis compensates for a weak reflection LM.

Result (45.7 min, $2.74), 24 mutations per benchmark:

| difference to plain, pp (all / where the arm acted) | HotpotQA | IFBench |
|---|---|---|
| plain_b (null) | −0.42 [−2.15, +1.46] | +0.31 [−0.97, +1.53] |
| adamast | **−3.47 [−8.68, +0.00]** / −1.67 [−4.38, +0.42] (n 8) | −0.49 [−1.46, +0.52] / −0.61 (n 22) |
| glitchmap | −0.07 [−2.43, +2.29] / **+4.33 [+2.67, +6.00] (n 5)** | +0.42 [−1.08, +1.91] / +0.28 (n 15) |

Reading: the first separation. With a weak reflection LM, AdaMAST's always-on diagnosis tends to hurt on HotpotQA
(−3.5 over all mutations), while GLITCHMAP's certified-only diagnosis helps where it fires (+4.3, all five positive
or zero) and does nothing elsewhere. n = 5 is too small to claim; IFBench is flat for both. Next (PS4): replicate on
48 fresh HotpotQA mutations and ablate the certification gate.

## PS4 — HotpotQA replication and gate ablation (node e3e74228, run c4b0247f, commit 9d87e67), started 2026-12-02 07:40

GLM reflection, Luna judge, HotpotQA only, 12 parents × 4 minibatches (seed 3). Arms: plain, plain_b, glitchmap
(gated), glitchmap_wide (provisional modes named too, judge on every failure), adamast. Child of PS3.

Repair 1 (2026-12-02 08:25): run c4b0247f answered nothing — a GLM reflection reply the JSON adapter could not
parse raised inside `propose_new_texts` and stopped the screen after 11 mutations (GEPA itself skips such a
mutation). Master 7a752a0 retries a failed proposal three times, then counts it as no mutation (parent kept,
`proposal_failed` recorded). Same node, merged fix, run e538e5d1.

Result (91.2 min, $4.48), 48 mutations:

| difference to plain, pp (all / where the arm acted) | HotpotQA |
|---|---|
| plain_b (null) | +0.76 [−1.08, +2.92] |
| glitchmap (gated) | −1.01 [−4.06, +1.70] / −0.50 [−3.50, +2.33] (n 10) |
| glitchmap_wide (provisional modes too) | −0.38 [−2.19, +1.77] / −0.53 [−2.34, +1.67] (n 47) |
| adamast | −1.04 [−2.81, +0.59] / −0.45 [−3.71, +2.20] (n 22) |

Reading: the PS3 signal does not replicate (−0.50 where GLITCHMAP acted, against +4.33 on n 5). Opening the gate
makes GLITCHMAP act on 47 of 48 mutations and changes nothing.

## Stop after PS4 (three of four children without a supported gain) — pooled over PS0–PS4, 2026-12-02 10:45

Paired differences to plain over every mutation of the five screens (bootstrap over mutations):

| arm | all mutations | where the arm acted |
|---|---|---|
| plain_b (null) | −0.11 [−0.81, +0.60] (n 228) | — |
| AdaMAST enricher | **−1.28 [−2.82, −0.06] (n 132)**; GLM reflection −1.51 [−3.06, −0.20] (n 96) | −0.28 [−1.42, +0.73] (n 74) |
| GLITCHMAP frozen | −0.63 [−1.51, +0.17] (n 228) | +0.65 [−0.25, +1.53] (n 81) |

What is established:
- The screen is unbiased: two plain samples of the same mutation agree (−0.11 over 228 pairs).
- The GEPA team's AdaMAST enricher makes single GEPA mutations slightly **worse** (−1.3 pp, CI below zero), mostly
  with a weak reflection LM; its whole-run gains (+2.3 / +8.6 / +9.7 pp, Sonnet 4.6, three seeds) are not reproduced
  by any of our measurements.
- No GLITCHMAP variant tried improves a mutation: mode labels (PS0), earlier examples of the planned mode (PS1),
  component targeting (PS2), weak reflection LM (PS3, PS4), an open gate (PS4). Where it acts the pooled estimate is
  +0.65 pp with an interval that includes zero.

Not explained: on the mutations where GLITCHMAP did not act (its reflective dataset identical to plain), its
children score −1.00 [−2.18, +0.10] below plain_b on the same 147 mutations. Inside the interval of chance, but in the
same direction on 7 of 9 benchmark-node cells; worth a look before any claim (arm order in the proposal loop is the
only difference left).

Decision: stop screening variations of diagnosis-in-reflection. Open directions are a choice for the user.

## PS5 — the GEPA team's model pair, current versions (node 6535927a), 2026-12-02

Claude Haiku 5.5 task model, Claude Sonnet 5.5 reflection LM and judge (Anthropic provider, no extended thinking),
IFBench only; taxonomies rebuilt by Sonnet 5.5 from 200 Haiku 5.5 base-program traces (GLITCHMAP certified M.2, M.3;
AdaMAST accepted). Preparation cost $16.14 (GLITCHMAP fit $10.61: certification reads 120 traces three times in two
rounds at $2/M input; AdaMAST generation $5.23; Haiku harvest $0.30), against an estimate of about $6.

Run a68d8556 answered nothing: launched by a systemd unit that waited for the taxonomies, it was killed with the
unit's control group a second after start (exit 143, empty log, no model call). Relaunch waits for the user's budget
decision (the screen itself needs about $13 more; proxy cap $25).

Relaunch (user approved, cap raised to $32), 2026-12-02 15:19: the stale run a68d8556 still showed "running" (its
supervisor died with the unit); cancel was recorded but could not be honoured, so the node was relaunched with
`orx exp run --force` from an SSH session (nohup), run 09688c83. Model calls confirmed (Haiku 5.5 via Anthropic).

Result (run 09688c83, 112.2 min, screen $13.63; with the taxonomies $29.77), IFBench, 24 mutations:

| arm | gain over parent, pp | difference to plain, all / where the arm acted |
|---|---|---|
| plain | −0.59 [−1.28, +0.14] (6 improved, 12 worse) | — |
| plain_b (null) | −1.11 [−2.64, −0.00] | −0.52 [−2.15, +0.80] |
| AdaMAST enricher (16 / 24 enriched) | −0.49 [−1.35, +0.38] | +0.10 [−0.76, +0.94] / +0.05 [−1.25, +1.30] (n 16) |
| GLITCHMAP frozen (6 / 24; one mutation's three proposals came back empty: counted as no mutation) | +0.03 [−0.83, +0.90] | +0.63 [−0.17, +1.39] / +0.56 [−1.39, +2.50] (n 6) |

Reading: with the GEPA team's model pair in its current versions, the AdaMAST enricher does nothing to a GEPA
mutation on IFBench (+0.10, interval ±0.9 pp): the post's +8.6 pp is not reproduced at the level where the enricher
acts. GLITCHMAP is +0.6 pp, inside the interval. With Haiku 5.5 the saved parents are already strong (one mutation
more often hurts than helps), so a mechanism has little room per step; this does not rule out a cumulative effect
over a whole run, which only multi-seed whole runs could show (about $250 at these prices).

## New direction (2026-12-03): GLITCHMAP 2, universal failure map

The PS0–PS5 stop analysis and the rethink (`docs/RETHINK-FABLE-20261203.md`, replays in `docs/rethink-replays/`)
closed diagnosis-as-feedback. GLITCHMAP 2 is a universal failure map for any agentic optimization method
(`docs/GLITCHMAP2.md`, `src/glitchmap/failmap.py`); GEPA is one testbed.

## G2 — stable-failure gate (preparation, 2026-12-03)

Question (proposer-agnostic; GEPA's reflective proposer is the instance): is a failure-driven proposal written from
failures that reproduce worth more than one written from re-rolls, and does a one-rollout confirmation halve the null
pass rate of the minibatch gate?

Design (`ps.py` mode `gate`): HotpotQA and HoVer, GLM 5.3 Flash for task and reflection (wafer/us), parents = 16
saved candidates of the Luna-variant GEPA runs, 6 minibatches each (96 mutations per dataset). Per mutation: parent on
3 training items (s1), its failed items re-run once (`confirm_failures`), parent again (s2, the null child), one plain
proposal, the child twice on the minibatch (c1, c2). Parents and every child that passes the plain gate
(sum c1 > sum s1) are scored on 60 PARETO rows.

Decision rule (fixed before the run, from the rethink section 6): **adopt** iff, pooled, plain-gate passers with
confirmed failures gain ≥ 2.0 pp more on the 60 rows than passers without (90 % bootstrap lower bound > 0) **and**
the null pass rate under confirmation is ≤ half the plain null rate. If only the second holds: **cost saver** iff
confirmation removes ≥ 20 % of validations and the confirmed passers' mean gain is not more than 0.5 pp below all
passers'. Otherwise **reject**. Power: about ±2.4 pp se on the difference; a 2–4 pp difference that does not clear the
bound → double the mutations once.
Estimated cost $2.8–3.5.

G2 launched 2026-12-03 (run 41127738, node 0b2b14b2) after two smoke runs ($0.03 together). The first smoke run
found that gate mode did not write result.json; fixed on master and merged into the node branch.

## G1u — the library map reproduces the rethink's R7 (free, 2026-12-03)

`experiments/replays/g1_map_policy.py`: `glitchmap.failmap.FailureMap` is driven only through its public calls
(`record_many`, `plan_rows`, `estimate`), as any optimizer would call them, over the 20 complete saved GEPA runs
(20 draws each). The setting is top 40 % + 10 % audit, with the first 3 candidates read in full.

| policy | rows read per later candidate | rmse of the estimated mean | corr | returned candidate in real top 3 | regret |
|---|---|---|---|---|---|
| map, parent imputation (library default) | 46.0 % | **1.36 pp** (R7: 1.33) | 0.952 | 93.8 % | 0.36 pp |
| map + audit shift | 46.0 % | 1.78 pp | 0.840 | 85.5 % | 0.71 pp |
| random rows, same count | 46.0 % | 2.65 pp | 0.784 | 79.5 % | 0.95 pp |
| random + audit shift | 46.0 % | 2.02 pp | 0.833 | 81.0 % | 0.84 pp |

The library matches R7. The difference is tie-breaking only. Shifting imputed rows by the audit stratum's change
hurts the map policy: the audit is drawn from the rows the map calls dull, so its shift is not representative. The
default is therefore off. Imputation chains along a lineage through `FailureMap.full_vector`.

## G3 — map-planned evaluation in a closed loop (preparation, 2026-12-03)

Question: a loop reads each new candidate only on the rows the failure map plans: the top 40 % by pool disagreement
plus a 10 % audit, with unread rows imputed from the parent. Does that hold up when the map steers the search itself,
at half the evaluation budget? GEPA is the instance. The policy is `integrations/gepa_control.MapEvaluationPolicy`,
a thin GEPA translation of `failmap.FailureMap`.

Design (`ps.py` mode `loop`, `loop.py`): HotpotQA and HoVer, GLM 5.3 Flash for task and reflection (wafer/us), one
seed, two whole GEPA runs per dataset:
- **plain** at the full anchor budget (6,871 / 7,051 calls). Its own state also gives plain@50 %. These runs double
  as RIDER-4D's S4 plain anchors.
- **map** at 50 %. At the end its top 3 by estimate are completed to full validation, the best real one is returned,
  and those rows count against its budget.
- **Mechanism audit** (outside the budget): the map run's top 5 and 5 random later candidates are completed.
- DEV300 for plain@100 %, plain@50 % and map@50 %.

Decision rule (fixed before the run, from the rethink section 6):
- **Mechanism.** Rows per later candidate ≤ 55 %, audit rmse ≤ 1.6 pp, the returned candidate inside the audited
  real top 3, and validated candidates per 1,000 calls ≥ 1.7 × plain, all on both tasks.
- **Outcome.** On the mean of the two tasks, DEV(map@50 %) ≥ DEV(plain@50 %) − 1.0 pp and ≥ DEV(plain@100 %) − 2.0 pp.
- **Repair and stop.** If the mechanism fails on rmse: one repair with top 50 % + 15 % audit, then stop.
- **Limits.** It is a non-inferiority check inside one-run noise (two plain-equivalent HoVer runs differed by 5 pp),
  so the decision rests on the mechanism gates. Estimated cost $7.9, of which $4.4 are the plain anchors.

## G2 — result (run 41127738, node 0b2b14b2, 78 min, $2.74)

| | HotpotQA | HoVer | pooled |
|---|---|---|---|
| minibatches whose failure reproduced on a re-run | 78 % (93 of 133 failed items stable) | 81 % (102 of 138) | — |
| null pass rate (parent re-run vs itself), plain gate | 36.5 % | 29.2 % | 32.8 % |
| null pass rate with confirmation | 21.9 % | 17.7 % | 19.8 % (−40 %, rule: −50 %) |
| real pass rate, plain / with confirmation | 45.8 % / 35.4 % | 37.5 % / 26.0 % | 41.7 % / 30.7 % (26 % of validations removed) |
| passer gain on 60 PARETO rows, confirmed / unconfirmed | −1.67 pp (n 34) / +0.17 (n 10) | +1.47 (n 25) / +5.30 (n 11) | **confirmed − unconfirmed −3.20 pp [−6.35, −0.02]** |

**Verdict under the fixed rule: REJECT.** Confirmation does not halve the null rate, and the proposals it keeps are
worse rather than better. The difference is pooled over 59 against 21 passers, so its upper bound only just
excludes zero.

What it teaches, for any failure-driven proposer:
- **The minibatch gate is mostly noise.** A re-run of the parent passes it 33 % of the time; real proposals pass
  42 %. About four in five passes are what a re-roll would also produce. This holds for any method that accepts
  "better on 3 items".
- **Stable failures are not better teaching material.** Proposals written from reproducible failures did not carry
  more real gain; if anything less. One reading: a stable failure is a hard item, and a rewrite aimed at it changes
  more of the program. A flaky failure leads to a conservative rewrite.
- **Post hoc, not a decision:** a child that passes the minibatch twice (c1 and c2) gained +1.69 pp [−1.14, +4.52]
  more than a single passer (49 against 31). A double-pass gate is a candidate for a later node, not a finding.

## G5 — executable failure signatures, any agent system (plan and fixed rule, 2026-12-03)

Question. Can the diagnostic LM write failure modes as **executable predicates** over a universal record view
(input, output, gold, the metric's own feedback, steps) that certify on held-out runs? If so, the report layer
needs no annotators and no κ: a predicate either fires or not, and certification is counting.

Why it is universal. The record view is what any agent, pipeline or program run can produce; the prompt and the
code are the same for every task (only the task name is passed); nothing depends on GEPA. Module
`src/glitchmap/signatures.py`: `record_view`, an AST-whitelisted evaluator (no attributes except string methods,
no dunders, no imports, no builtins), `induce_predicates`, `certify`, `select_cover`.

Design (`ps.py` mode `signatures`, `sigscreen.py`). Base-program runs of HotpotQA, HoVer and IFBench (200 each, the
same saved traces as the rethink report). Split into halves, stratified by failed/passed, by a hash of the input key
(seed 0). The LM (GLM 5.3 Flash, wafer/us) sees only half A: 3 rounds of 12 failed + 6 passed runs, up to 8
predicates per round. Certification and selection on half B only:
- support ≥ 4 failures;
- Newcombe lower bound of (fire rate on failures − fire rate on passes) > 0;
- false fire on passes ≤ 10 %;
- coverage ≤ 85 % of failures (above that it restates the failure);
- errors on ≤ 20 % of records.

Then a greedy cover keeps each predicate that adds ≥ 3 % of B failures.

Reference. The hand signatures of the rethink report (1.5), re-expressed in the same predicate language. Their shares
reproduce the report: HotpotQA 44 / 22 / 24 %, HoVer 75 / 22 %, IFBench 61 / 18 / 9 %. The 7 with share ≥ 10 % are
"major".

Decision rule (fixed before the run):
- **ACCEPT** iff all three hold:
  - on every dataset the selected set covers ≥ 70 % of half-B failures with ≥ 2 predicates;
  - at least 5 of the 7 major hand signatures are recovered (Jaccard ≥ 0.5 on half-B failures with one selected
    predicate);
  - the run costs ≤ $1.
- Otherwise **REJECT**, naming the failing clause.

Calibration. With the hand signatures fed in as an oracle "LM" (offline, $0), the rule gives ACCEPT: coverage
88.6 / 98.1 / 81.8 %, recovery 7/7. So the rule is reachable, with margin. A first oracle run with an unstratified
split failed IFBench, because half B held only 13 of 44 failures; that is why the split is stratified.

Next if ACCEPT: predicates replace the LLM-annotated modes in the report; fixability per predicate from the pool
matrix (free replay on saved GEPA states). Next if REJECT on recovery: one repair child that adds the rethink
helpers' idioms as worked examples in the prompt, then stop.

## G5 — result (run d39e6c7f, node e168cc2b, 1.3 min, $0.012)

| | HotpotQA | HoVer | IFBench |
|---|---|---|---|
| proposed / executable / certified / selected | 16 / 12 / 3 / 2 | 16 / 13 / 3 / 2 | 17 / 16 / 2 / 1 |
| coverage of half-B failures (hand set) | 97.7 % (95.5 %) | 84.6 % (100 %) | 81.8 % (95.5 %) |
| union false fire on half-B passes | 1.8 % | 0.0 % | 0.0 % |
| major hand signatures recovered (Jaccard ≥ 0.5) | 1 / 3 (verbose 0.87) | 1 / 2 (missed-1 0.63) | 1 / 2 (verbatim 0.61) |

**Verdict under the fixed rule: REJECT (coverage, recovery).**
- **Coverage.** It failed only on IFBench, and only on "≥ 2 predicates": one predicate covers 82 %.
- **Recovery.** 3 of 7.

What it teaches:
- **Executable modes work as a format.** The LM wrote 49 predicates for $0.012; 41 ran. Counting certified 8, with
  almost no false fire, and it rejected restatements by itself: "feedback says missed" covers 100 % and was rejected.
- **The modes are coarse.** The LM separates "verbose answer" from "wrong answer", but does not split "wrong answer"
  by where it went wrong (never retrieved / retrieved and lost). That split is exactly what decides fixability:
  62 % against 14–20 % solved by GEPA's best program. IFBench: one "repeat the request" mode merges compliance
  failures with refusals (25 % against 62 % fixable).
- **A third of the failures are execution errors** (fields indexed past the end, `.get`). The LM never saw the error.

## G5r — repair child (plan and fixed rule, 2026-12-03)

The one repair allowed by the G5 plan. Three general mechanisms, none specific to these tasks:
1. **Error feedback.** A predicate that raises is sent back once with its first exception.
2. **Provenance helpers** in the predicate language: `trail`, `first_seen`, `lost_at`, `components`. They say where
   along the steps a piece of text (the gold, an entity) was obtained and where it disappeared; that works for any
   multi-step agent.
3. **Refinement.** A predicate that covers > 35 % of the induction half's failures with ≤ 10 % false fire is sent
   back with the failed runs it covers, to be split into 2–4 mechanisms. A certified parent is dropped from
   selection when its certified children cover ≥ 80 % of its failures.

Guard against designing for the reference: the hand signatures are never shown to the LM, and **the split seed
changes to 1**, so half B is new to the designer. Oracle calibration on seed 1: ACCEPT, 95.5 / 98.1 / 77.3 %, 7/7.

The rule is unchanged from G5 (≥ 70 % with ≥ 2 predicates per dataset, ≥ 5/7 recovered, ≤ $1). If G5r is also a
REJECT, the line stops (repair cap). Executable predicates then go into the report only as a deterministic layer,
with hand signatures where a metric's feedback allows them.

### G5 — post hoc: do the LM's modes predict fixability? (free replay `experiments/replays/g5_fixability.py`)

The rule measured agreement with the hand modes. The question that matters for a report is a different one: does a
mode say what an optimizer can fix? The test: the base program's failures in six saved GEPA runs, on the same
validation rows. This is descriptive, not a decision.

| mode (all 200 runs) | share | best program solves | nobody solves |
|---|---|---|---|
| HotpotQA, LM: verbose answer wrapping the gold | 52 % | 67 % | 23 % |
| HotpotQA, LM: wrong entity named | 44 % | 19 % | 64 % |
| HotpotQA, hand: verbose / lost / never retrieved | 44 / 22 / 24 % | 62 / 14 / 20 % | 27 / 61 / 71 % |
| HoVer, LM: premature "supported" on partial retrieval | 26 % | **57 %** | **10 %** |
| HoVer, LM: missed evidence never queried | 55 % | 34 % | 36 % |
| HoVer, hand: missed 1 / missed 2+ | 75 / 22 % | 44 / 32 % | 25 / 40 % |
| IFBench, LM: verbatim repeat violated | 80 % | 32 % | 43 % |
| IFBench, hand: repeat / refused | 61 / 18 % | 25 / 62 % | 46 / 29 % |

- **HotpotQA.** The LM's two modes separate "fixable by instructions" from "not" as sharply as the hand modes do.
- **HoVer.** The LM found a mode that the hand signatures do not have, and it is more discriminative: 57 % fixable
  against 44 / 32 %.
- **IFBench.** The LM merged refusals into one mode and lost the most fixable sub-mode.

So "recovery of the hand modes" undervalues the LM, and a fixability-based criterion is the better target for the
next design. It is not applied to G5 or G5r: their rule is fixed.

## G5r — result (run f011c72d, node 6dc00a6b, 3.6 min, $0.029)

| | HotpotQA | HoVer | IFBench |
|---|---|---|---|
| proposed / executable / certified / selected | 28 / 20 / 8 / 4 | 28 / 18 / 5 / 3 | 31 / 25 / 10 / 3 |
| where the selected ones came from | 2 repaired, 2 refined | 3 refined | 1 induced, 2 refined and repaired |
| coverage of half-B failures (hand set) | 84.1 % (95.5 %) | 82.7 % (100 %) | 100 % (86.4 %) |
| union false fire on half-B passes | 0 % | 0 % | 0 % |
| major hand signatures recovered | 2 / 3 (verbose 0.75, never retrieved 1.00) | 0 / 2 | 1 / 2 (verbatim 0.80) |

**Verdict under the fixed rule: REJECT (recovery 3/7).** Coverage now passes on every task.
- **All three repair mechanisms were used.** Every task's selected set has refined children, two have repaired
  predicates, and the LM now uses `first_seen` ("gold never surfaced in any step" matches the hand mode exactly).
- **Why recovery fails on HoVer.** The LM splits failures by what the pipeline *did* (declared support after hop 1;
  flagged the missing evidence itself; re-verified after declaring support). The hand modes split by *how many*
  documents were missed. Both partitions are valid; they are different axes.
- **The line stops here, by the repair cap.** "Agreement with the hand modes" is the wrong target. Next is a new
  question, not a repair.

Post hoc, the same replay (all 200 runs, six saved GEPA runs):

| mode | share | best solves | nobody solves |
|---|---|---|---|
| HotpotQA: formatting feedback ignored | 49 % | **73 %** | 17 % |
| HotpotQA: parenthetical gloss | 19 % | 45 % | 44 % |
| HotpotQA: gold never surfaced in any step | 23 % | 18 % | 73 % |
| HotpotQA: answer shorter than gold, lacks qualifier | 13 % | **3 %** | 89 % |
| HoVer: premature support in hop 1 | 34 % | 55 % | 14 % |
| HoVer: pipeline itself flags missing evidence | 28 % | 29 % | 41 % |
| IFBench: answered but skipped the repeat | 75 % | 31 % | 43 % |
| IFBench: quantity constraint underfilled | 16 % | 48 % | 23 % |

## G6 — do executable LM modes predict what an optimizer can fix? (plan and fixed rule, 2026-12-03)

Question. A report mode is useful when it tells the user which failures an optimizer will fix. Is the LM's partition
of failures into executable modes as predictive of that as the hand signatures?

Design:
- **Pipeline.** The G5r pipeline unchanged: induction, error repair, refinement, certification, selection. The split
  seed is new (2).
- **Unit.** (row, saved GEPA run) pairs where the run's seed program failed the row, on half B; six saved runs.
- **Outcome.** The run's best program solves the row.
- **Partition.** Each half-B failure goes to the first mode that fires: selected order for the LM, listed order for
  the hand set. A failure no mode fires on goes to "other".
- **Statistic.** ε² (η² corrected for the number of modes) of the outcome on the mode. The bootstrap is over rows.
- **Data.** `experiments/screens/data/gepa_fates.json` holds the seed, best and any-candidate scores per run, built
  from the rethink data.

Decision rule (fixed before the run):
- **ACCEPT** iff the mean over the three tasks of ε²(LM) − ε²(hand) ≥ −0.02, and the run costs ≤ $1.
- **Superiority** (a bootstrap lower bound > 0) is reported, not required.

Calibration:
- With the hand signatures as an oracle "LM" on seed 2: ACCEPT, diff ≈ 0.
- The hand partition carries almost all its information on HotpotQA (ε² 0.35). On HoVer and IFBench it carries
  little: 0.02 and −0.02. A floor on every task was planned and dropped before the run, because the hand set
  itself fails it.

Limits:
- The outcome comes from the same six saved runs the designer saw in the G5 post hoc table. The modes are new
  (seed 2), the runs are not.
- The pairs inside a row are correlated; the bootstrap resamples rows to account for that.

## G6 — result (run 921e2d43, node d6e87b7e, 4.8 min, $0.024)

| | HotpotQA | HoVer | IFBench |
|---|---|---|---|
| executable / certified / selected | 9 / 2 / 2 | 19 / 1 / 1 | 27 / 8 / 3 |
| coverage of half-B failures | **43.2 %** | **9.6 %** | 95.5 % |
| ε² LM / hand | 0.123 / 0.352 | 0.004 / 0.017 | −0.025 / −0.018 |
| LM − hand [95 % bootstrap over rows] | −0.229 [−0.398, −0.035] | −0.013 [−0.086, +0.066] | −0.007 [−0.065, +0.031] |

**Verdict under the fixed rule: REJECT.** The mean difference is −0.083; the rule required ≥ −0.02.

The finding is instability, not a different axis:
- **The same pipeline on a third split lost most of its coverage.**

  | | HotpotQA | HoVer | IFBench |
  |---|---|---|---|
  | split seeds 0 / 1 | 97.7 / 84.1 % | 84.6 / 82.7 % | 81.8 / 100 % |
  | split seed 2 | 43.2 % | 9.6 % | 95.5 % |

  HotpotQA's verbose-answer mode, the most fixable one, was not certified this time and fell into "other".
- **The post hoc fixability table of G5 and G5r did not replicate** as a property of the pipeline. One induction
  run is a sample, not a report.
- **What does hold across all three runs.** Every certified predicate fired on ≤ 2 % of passes. The provenance
  helpers produce the exact "gold never obtained" mode each time (Jaccard 1.00 with the hand mode in G5r and G6).
  So counting certification is reliable; induction is the noisy part.

Status of the line: three nodes, three REJECTs. Executable signatures stay in the package as a deterministic layer
(`signatures.py`, safe evaluator, counting certification), usable with hand-written or metric-derived predicates.
LM induction of them is not claimed. If it is taken up again, the next question is stability: a union over several
induction draws, certified once. That would be a new node with its own rule, not a repair.

## G3 — result (run 3a31316f, node fab64a0a, 4.1 h, $7.23)

| | HotpotQA | HoVer |
|---|---|---|
| rows read per later candidate (≤ 55 %) | 46 % ✓ | 46 % ✓ |
| audit rmse, completed candidates (≤ 1.6 pp) | 1.01 pp over 10 ✓ (bias −0.30) | 1.24 pp over 9 ✓ (bias −0.37) ¹ |
| returned candidate inside the audited real top 3 | ✓ | ✓ |
| validated candidates per 1,000 calls, map / plain (ratio ≥ 1.7) | 5.08 / 3.02 = **1.685 ✗** | 5.38 / 3.00 = 1.79 ✓ |
| DEV300: map@50 % / plain@50 % / plain@100 % | **79.0** / 77.0 / 77.3 | 69.7 / 63.3 / 71.3 |
| calls including the top-3 completion (map) | 4,029 of 6,871 | 3,855 of 7,051 |

¹ Corrected 2026-12-04: on HoVer candidate 2 had been read in full, so 9 of the 10 audited candidates carried an
estimate.

Outcome on the mean of the two tasks:
- map@50 % **74.33** = plain@100 % **74.33**.
- map@50 % is **+4.17 pp** over plain@50 % (70.17).
- Both outcome gates pass (≥ plain@50 − 1.0 and ≥ plain@100 − 2.0).

**Verdict under the fixed rule: MECHANISM FAILED.** Seven of eight mechanism checks pass. The failure is the HotpotQA
throughput ratio, 1.685 against 1.7. The pre-registered repair covers an rmse failure only, so none applies; the
verdict stands as written.

Reading, not a decision:
- The estimate is accurate (rmse 1.0–1.2 pp, as the G1u replay predicted: 1.36). It picks a real top-3
  candidate, and reads 46 % of rows.
- On one seed, with the noise of whole runs (5 pp between two plain-equivalent HoVer runs), the map run at half the
  budget matched the plain run at the full budget on DEV. It also beat the plain run's own half-budget point.
- The throughput miss comes from HotpotQA's map run spending its rows on 19 candidates where the plain run reached 22.
  The ratio counts candidates, not progress.
- The plain runs are also RIDER-4D's S4 anchors: HotpotQA DEV 77.3, HoVer DEV 71.3, GLM 5.3 Flash on wafer/us,
  seed 0.

Next:
- **G4u.** The same map policy (`MapEvaluationPolicy`, no GEPA-specific logic beyond the adapter) on a second
  optimizer, as the universality question. This is a new node with its own rule.
- A second seed of G3 would only be run on the user's request (one-seed policy).

## G4u — the same map inside a second optimizer, MIPROv2 (plan and fixed rule, 2026-12-04)

Question: is the failure map an optimizer-agnostic service, or a GEPA device? MIPROv2 searches differently from
GEPA: Optuna proposes combinations of instructions and few-shot demos, scores each trial on a random minibatch of 35
validation rows, and every few trials fully evaluates the combination with the best mean trial score. The map enters
through the one function both kinds of evaluation go through (`eval_candidate_program`), with no change to MIPROv2:
`integrations/mipro_control.MapMinibatchEvaluator`.

Design (`ps.py` mode `mipro`, `mipro_loop.py`): HotpotQA and HoVer, GLM 5.3 Flash as task and prompt model
(wafer/us), one seed, two whole MIPROv2 runs per dataset with identical settings (auto `medium`, 4 bootstrapped +
4 labeled demos, minibatch 35, full evaluation every 5 trials; train = FIT, valset = PARETO 300):
- **plain**: the stock minibatch (same rng draw), its raw mean is the trial score.
- **map**: 30 rows the map ranks most informative among the program's unread rows plus 5 random audit rows; the trial
  score is the map estimate (read rows as read, the rest imputed from the best fully evaluated program).
- Full evaluations are stock in both arms, so both arms read the same number of rows: the map changes only what
  Optuna learns from and which combinations get a full evaluation.
- MIPROv2 returns its best fully evaluated program; DEV300 of it.

Decision rule (fixed before the run):
- **Mechanism.** For every full evaluation after the default program's, the objective MIPROv2 selected it on (the
  mean of its trial scores) against its full score. Pooled over both tasks: MAE(map) ≤ 0.75 × MAE(plain), and
  |bias(map)| ≤ max(|bias(plain)|, 1.0 pp). At least 4 such pairs per arm, else INCOMPLETE.
- **Outcome.** Mean DEV300 over the two tasks: map ≥ plain − 1.0 pp.
- **ADOPT** iff both hold; "MECHANISM OK, OUTCOME NOT" or "MECHANISM FAILED" otherwise.
- **Limits.** One seed, whole-run noise of several pp on DEV, so the decision rests on the mechanism. The plain arm is
  stock MIPROv2 at `medium`, not RIDER's earlier `heavy` contracts (open-inference, another provider). Own budget
  proxy (port 8796, cap $12).
- **Smoke** (HotpotQA, 20 val rows, 6 trials, minibatch 8, $0.09, 7.7 min): both arms ran end to end through the
  patched function, on wafer/us, with the same rows read (128). Objective error on 3 full evaluations: plain MAE
  10.8 pp (bias +10.8, the winner's curse of a small random minibatch), map 3.3 pp (bias −3.3). Not evidence, a check.

## G4u — result (run 2d5fdd6e, node 1acccb18, 2.85 h, $9.63): INCOMPLETE

| | HotpotQA plain | HotpotQA map | HoVer plain | HoVer map |
|---|---|---|---|---|
| trials / full evaluations / valset rows read | **crashed at trial 54** | 57 / 13 / 5,895 | 57 / 13 / 5,895 | 57 / 13 / 5,895 |
| objective MIPROv2 selected on − full score: MAE (bias) | — | 2.92 pp (−0.06) | 7.10 pp (+7.10) | 2.79 pp (+0.49) |
| DEV300 of the returned program | — | 78.3 | 71.3 | 72.7 |

**Verdict under the fixed rule: INCOMPLETE (missing run).** HotpotQA plain stopped at trial 54: GLM returned
non-JSON answers on 12 rows of one minibatch, dspy's Evaluate hit `max_errors` and raised. The stock
`eval_candidate_program` catches that and scores the trial 0.0; the adapter did not. That is an adapter defect, not
part of either arm's design. Fixed on master (1da5887): an evaluation that raises scores 0.0 and is logged, exactly as
stock. The three finished runs never raised, so the fix changes nothing in them.

Reading, not a decision (HoVer, the one complete pair): the map objective's error is 2.6× smaller than the random
minibatch's (2.79 vs 7.10 pp), and the plain objective carries the whole winner's curse (+7.1 pp: the combination with
the best minibatch mean is always overrated); the map's is +0.5. DEV: map +1.3 pp.

Repair (one, per the repair cap): child node G4u-r reruns only HotpotQA plain with the fix and reuses the three
finished runs; the rule is unchanged.

## G4u-r — result (run 2a84f65e, node 77c13de7, 1.7 h, $2.19; G4u + G4u-r $11.82): **ADOPT**

HotpotQA plain rerun with the error-catching adapter (its last full evaluation, 300 rows, raised and scored 0.0, as
stock, so plain has 12 valid full evaluations and map 13; corrected 2026-12-04, it was first written as a
minibatch); the three other
runs reused from G4u (2d5fdd6e).

| | HotpotQA plain | HotpotQA map | HoVer plain | HoVer map |
|---|---|---|---|---|
| trials / full evaluations / valset rows read | 57 / 13 / 5,595 | 57 / 13 / 5,895 | 57 / 13 / 5,895 | 57 / 13 / 5,895 |
| objective − full score: MAE (bias) | 9.46 pp (+9.46) | 2.92 pp (−0.06) | 7.10 pp (+7.10) | 2.79 pp (+0.49) |
| best full valset score | 79.0 | 79.0 | 72.0 | 73.3 |
| DEV300 of the returned program | 76.3 | **78.3** | 71.3 | **72.7** |

Under the fixed rule:
- **Mechanism.** Pooled over 23 / 24 full evaluations: MAE map **2.86** vs plain 8.23 pp (ratio 0.35 ≤ 0.75 ✓);
  bias map +0.22 vs plain +8.23 pp ✓.
- **Outcome.** Mean DEV300 map **75.50** vs plain 73.83 (+1.67 pp; non-inferiority at −1.0 ✓).
- **Verdict: ADOPT.**

Reading:
- The stock objective is the winner's curse in pure form. Every combination MIPROv2 fully evaluated had been seen on
  one minibatch of 35 rows, and was picked because that minibatch scored high: it was overrated by 8 pp on average,
  every time. The map estimate, at the same row cost, is off by under 3 pp and nearly unbiased.
- The same `FailureMap` with no change, behind a short adapter of the one function MIPROv2 evaluates through, does
  for MIPROv2 what `MapEvaluationPolicy` did for GEPA in G3 (rmse 1.0–1.2 pp there, at half the rows). The map is not
  a GEPA device.
- DEV gains (+2.0, +1.3 pp) are inside one-seed noise; the claim rests on the mechanism.
- Limits: one seed, two tasks, GLM only, MIPROv2 at `medium`.

## Audit of G3 and G4u (2026-12-04, independent re-analysis of every log)

Full text, replay scripts and outputs: [GLITCHMAP-FABLE-ANALYSIS-20261204.md](GLITCHMAP-FABLE-ANALYSIS-20261204.md),
`docs/fable-20261204/`. The verdicts above stand as written under their rules; what they show changes.

- **G4u-r (MIPROv2).** The numbers reproduce. A constant predictor, "the current reference's full score, no rows
  read", has MAE 3.42 / 3.61 / 3.92 pp on the same full evaluations (three ways of choosing the reference), against
  2.86 for the map and 8.23 for the stock minibatch. The pre-registered rule (MAE ≤ 0.75 × plain) is passed by the
  constant too, so it did not test the map. About 85-90 % of the improvement is shrinkage to the incumbent. The map
  objective also jumps by up to ~15 pp when the reference changes.
- **G3 (GEPA).** The estimates were accurate, but the search changed: the three warm candidates, read in full, owned
  the per-row Pareto fronts and were parents in 50-54 % of the map runs' iterations, against 9-17 % in plain. The
  1.685 throughput miss and the 1.79 pass both follow from warm-up arithmetic. The +4.17 pp DEV over plain@50 % is
  within one-seed noise (5 pp between two plain-equivalent HoVer runs).
- **Code defects found** (fixed on master the same day unless noted): `GEPAResult.best_idx` was taken over raw means
  of the rows read, so `dspy.GEPA` would have returned the wrong program (0.848 raw vs 0.783 real; G3 itself picked
  through the policy and was not affected); imputed scores were clipped to [0, 1]; rows missing from the reference
  left the denominator; `audit_flips` was computed and never used, while the design note suggested a safeguard.
- **Population.** Over 67 saved runs on 12 benchmarks, the 2.0 estimator (unread rows equal to the parent) erred by
  4.31 pp at 46 % of the rows; a random subset of the same size by 2.80; with a James-Stein-shrunk audit shift 1.86-2.23.
- **What is not claimed:** that the map removes the winner's curse in MIPROv2; that G3 ran "the same search at 46 %
  of the validation cost"; any DEV gain from G3 or G4u.
- **The finding that survives:** item difficulty is a property of the task (per-row solve rates correlate 0.91-0.95
  across runs; rows no GEPA candidate solved are not solved by MIPROv2, SIMBA or MORPHEN forms either). A map carried
  from earlier runs estimates better than an in-run map (1.30 vs 1.63 pp) with no warm-up, and a failure on a dead
  training row is repaired 5.1 % of the time against 29 % on a hard row (observational, from saved traces). Tested
  next by P1 and P2.

## P1 — randomized repair test (plan and fixed rule, 2026-12-04)

Question: is a parent's failure on a hard training row repaired more often than one on a dead row, with the rows
assigned at random? The observational split (5.1 % vs 29 %, E9 of the audit) could come from the parents.

Design (`ps.py` mode `repair`, `repair.py`): HotpotQA and HoVer, GLM 5.3 Flash as task and reflection model
(wafer/us), one seed. Classes of the 150 FIT rows from the carried map built without the G3 plain run
(`experiments/screens/build_taskmaps.py` → `data/taskmap_<ds>_p1.json`; dead = solved in ≤ 5 % of ≥ 6 earlier
observations, hard = 5-50 %; HotpotQA 10 dead / 31 hard rows, HoVer 12 / 49). 200 proposals per arm per task, the arm
of each proposal by a balanced coin flip:
- parent: a candidate of the G3 plain run (3a31316f), drawn uniformly;
- rows: **dead** arm, 3 dead rows; **hard** arm, 1 hard row + 2 non-dead rows; re-drawn within the arm while the
  parent passes all three (up to 8 times), as GEPA skips perfect minibatches;
- GEPA's own step on them: parent traces, reflective dataset for one component (round robin), GEPA's proposer, the
  child run on the same 3 rows. Repair = the child solves a row the parent failed, by the row's map class.

Decision rule (fixed before the run): **SUPPORTED** iff on both tasks repair(hard) ≥ 2 × repair(dead), the 95 %
bootstrap interval of the ratio (over proposals) is above 1, and repair(dead) ≤ 10 %. If repair(dead) > 15 % on either
task: **DROP PROPOSER CONSUMER** (no fixability sampler). Otherwise **NOT SUPPORTED**. Estimated cost ≈ $2.

## P2 — GEPA's second run with the carried map (plan and fixed rule, 2026-12-04)

Question: on a task that has been optimized before, does a map carried from the earlier runs make the next GEPA run
cheaper without distorting it?

Design (`ps.py` mode `carried`, `carried_loop.py`): HotpotQA and HoVer, one GEPA run each, GLM 5.3 Flash (wafer/us)
for every role, one seed, the same budget (6,871 / 7,051 metric calls) and settings as the G3 plain runs, which are
reused as the baseline. `CarriedMapPolicy` with `data/taskmap_<ds>_p2.json` (every earlier GLM run on the task, G3
included): a new candidate is read on the contested and unknown rows plus a random 15 % audit (at least 8) of the dead
and settled rows, scored as parent + James-Stein shrunk audit shift; the completed vector enters GEPA's state and the
Pareto fronts; the fixability sampler keeps dead training rows out of reflection minibatches. The run returns its best
candidate by estimate. Outside the budget: 8 random sparsely read candidates read in full on PARETO, and every
candidate of the new and the baseline runs read on DEV300.

Decision rule (fixed before the run), on both tasks: (i) validated candidates per 1,000 metric calls ≥ 1.6 × the
baseline's; (ii) estimate rmse on the 8 audited candidates ≤ 2.0 pp; (iii) share of iterations whose parent is the seed
≤ baseline + 10 pp; (iv) paired-by-item DEV300 difference of the returned programs (new − baseline plain@100), lower
95 % bound ≥ −3 pp. **PASS** iff all four hold on both tasks; (i) or (ii) failing on either task: **STOP EVALUATOR
CONSUMER**; otherwise **FAIL**. With one seed it cannot show that the final program is better, only that the run was
cheaper, its estimates accurate and its search undistorted. Estimated cost ≈ $10.

Both nodes share one budget proxy (port 8797, root /root/glitchmap5, cap $16, wafer/us).

**2026-12-04, launch of P1 (run bf1d2433) and P2 (run 9d181794): infrastructure failure, no answer.** About two
minutes after P1 started, OpenRouter began refusing every call with HTTP 402 "Insufficient credits" (the account's
credits, not the key's limit, which still had $138.9). DSPy scores a refused call 0.0 and continues, so both runs were
cancelled by hand. Neither answers its question; both are relaunched unchanged once credits are restored. Added to
the harness before the relaunch: if the last 50 calls of a node through the proxy are all refused, `ps.py` stops the
run and reports the refusal instead of a result.

## P1 — result (run 323267fc, node d3fe8209, 42 min, $1.56): **SUPPORTED**

Relaunch after the credits were restored, unchanged. From the run's own result block:

| task | proposals (dead / hard arm, skipped) | repair, dead rows | repair, hard rows | repair, easy rows | ratio hard / dead, 95 % CI | children better than parent (dead / hard arm) |
|---|---|---|---|---|---|---|
| HotpotQA | 200 / 200, 0 | 6.62 % of 589 | 35.98 % of 239 | 55.56 % of 54 | 5.43 [3.74, 8.75] | 27 / 90 |
| HoVer | 200 / 200, 0 | 3.24 % of 587 | 27.36 % of 307 | 57.58 % of 33 | 8.45 [5.58, 14.56] | 18 / 70 |

Every check of the fixed rule holds on both tasks (ratio ≥ 2, interval above 1, repair on dead rows ≤ 10 %). With the
parent held fixed and the rows assigned at random, GEPA's proposer repairs a dead row about one time in twenty and a
hard row about one time in three; the observational split of the audit (5.1 % vs 29 %) was not an artefact of the
parents. A dead row costs the proposer three reflection slots for close to nothing. The proposer consumer (the
fixability sampler) stays; whether it pays for itself inside a whole run is P2's question, not this one's.

## P2 — result (run f2da5116, node 41f0d5c7, 7.5 h, $14.46): **STOP EVALUATOR CONSUMER**

Relaunch after the credits were restored, unchanged. From the run's own result block:

| | HotpotQA | HoVer |
|---|---|---|
| metric calls (budget) | 6,875 (6,871) | 7,165 (7,051) |
| candidates | 40 | 33 |
| validated per 1,000 calls (baseline) | 5.673 (3.015): **×1.88** | 4.466 (3.004): **×1.49** |
| share of PARETO rows read per sparse candidate | 49 % | 65 % |
| (ii) estimate rmse / bias, 8 candidates read in full | 0.67 / +0.33 pp | 1.66 / −1.41 pp |
| (iii) seed as parent (baseline) | 2.3 % (2.7 %) | 6.1 % (18.3 %) |
| (iv) DEV300, returned program − baseline plain@100 | −0.33 pp [−3.33, +2.67] | −3.0 pp [−8.0, +2.0] |
| checks i / ii / iii / iv | ✓ ✓ ✓ ✗ | ✗ ✓ ✓ ✗ |

Fixed rule: (i) fails on HoVer, so the evaluator consumer of the carried map (`CarriedMapPolicy`) is stopped. On
HoVer the map calls more rows contested (65 % read against 49 % on HotpotQA), so the saving is smaller, and the
estimate is biased low by 1.4 pp. The estimates themselves are accurate on both tasks (rmse under 2 pp) and the search
is not pulled back to the seed; what fails is the throughput on one task and the DEV check on both. (iv) fails by
0.33 pp on HotpotQA and is wide on HoVer; with one seed this is not evidence that the returned programs are worse,
only that the run could not show they are not. For scale: the same baseline program read twice on DEV300 gave 78.3 vs
77.3 % (HotpotQA) and 69.3 vs 71.3 % (HoVer), i.e. one to two points between reads at temperature 0.6.

What stays: the proposer consumer (fixability sampler), on P1's randomized evidence; its effect inside a whole run is
not separable here, because P2 ran it together with the evaluator. The reporter consumer (`ceiling`,
`crossfit_leader`) is not touched by either test.

Infrastructure note: at about 18:18 the shared proxy's cap was raised from $16 to $24 and the proxy restarted (one
second), because the DEV300 reads would otherwise have reached the cap before the end. Every call after the restart
returned 200 and the run log shows no connection error; the clients retry up to eight times.

## Round after P1 and P2 (plan and fixed rules, 2026-12-05)

The carried map has three consumers: the evaluator (P2: stopped), the proposer (P1: supported) and the reporter
(`ceiling`). This round tests the proposer alone inside whole GEPA runs, descending onto P1, and measures the
reporter's input, a sibling of P1 and P2 under G4u-r. Every node: GLM 5.3 Flash for every role, wafer/us, one seed,
proxy port 8798 (root /root/glitchmap6, cap $20), BM25 on 8792.

### P5a / P5b — the fixability sampler in a whole GEPA run (children of P1)

Question: with GEPA's stock evaluator (every child read on all PARETO rows), does keeping dead training rows out of
reflection minibatches (P5a), or also putting at least one hard row into each (P5b), make GEPA reach a better
program at the same budget? Design (`ps.py` mode `sampler`, `sampler_loop.py`): HotpotQA and HoVer, the same budget
and settings as the G3 plain runs (3a31316f), reused as the baseline; the training-role map P2 used
(`taskmap_<ds>_p2.json`); the only change is the batch sampler (`make_fixability_sampler(max_dead=0, min_hard=0|1)`).
Measured: best full PARETO score at the budget and its anytime mean over the budget, acceptance rate of proposals,
minibatch composition, and DEV300 of this run's and the baseline's returned programs, both read in the run, paired.

Decision rule (fixed now), per node, with d = best PARETO score − the baseline's on each task: **ADOPT** iff the mean
d over the two tasks ≥ +1.0 pp, d ≥ −1.0 pp on each task and the DEV lower 95 % bound ≥ −3 pp on each task;
**NEUTRAL** iff not ADOPT, mean d ≥ −1.0 pp and the DEV bounds hold; **REJECT** otherwise. Winner of the round: the
better verdict, then the higher mean d; the winner becomes the parent of the next proposer round. One seed: a
difference of one or two points between two GEPA runs is within run-to-run noise, so NEUTRAL is the expected outcome
of a mechanism that is right but small; only ADOPT changes the library's default. Estimated cost ≈ $3-4 per node.

### A1 — solvability audit of the rows nobody solves (sibling of P1 and P2)

Question: are the PARETO rows solved by fewer than 2 % of all GLM candidates (HotpotQA 36, HoVer 21, IFBench 3;
`docs/fable-20261204/out/e4_never_solved_*.json`) defects of the item or of the programs? Design (`ps.py` mode
`audit`, `audit.py`): each row run again with the seed program and the best candidate of a saved GLM GEPA run on the
task (G3 plain for HotpotQA and HoVer, R166 for IFBench), two reads each, predictions kept, plus 10 control rows per
task solved by 30-70 % of candidates. Every read keeps the item, gold, prediction, strict score, the metric's feedback
and a lenient match. The rows are then labelled by hand: gold-format artefact, ill-posed or unscorable, genuine model
failure.

Decision rule for the next step (fixed now): if on HotpotQA at least half of the dead rows are item defects
(gold-format or ill-posed), the reporter consumer ships a defect list and the next node tests selection on PARETO
without those rows; otherwise the dead rows are taken as genuine and the ceiling stands. Estimated cost < $0.50.

## A1 — result (run 4c897ac4, node 3bbb6fd1, 3 min, $0.10): **item defects dominate on HotpotQA**

From the run's result block (seed and best program, two reads each; control = 10 rows solved by 30-70 % of
candidates):

| task | dead rows | strict pass in this audit | rows passing a lenient match | control strict pass |
|---|---|---|---|---|
| HotpotQA | 36 | 0 of 144 reads | 17 of 36 | 47.5 % |
| HoVer | 21 | 2 of 84 reads (one row) | — (retrieval score) | 60 % |
| IFBench | 3 | 0 of 12 reads | — | 55 % |

Hand labels of every row, with the reason (`experiments/screens/data/a1_labels.json`):

| task | gold-format artefact | ill-posed / unscorable | genuine failure | solved here | item defects |
|---|---|---|---|---|---|
| HotpotQA | 17 | 13 | 6 | 0 | **30 of 36 (83 %)** |
| HoVer | 1 | 1 | 18 | 1 | 2 of 21 (10 %) |
| IFBench | 0 | 3 | 0 | 0 | 3 of 3 |

- HotpotQA: the program's answer is right but exact match fails on 17 rows (full legal names: "Ronald Eugene Rivera"
  for "Ron Rivera"; a clause: "located in Frankfurt"; a unit: "61 sqkm"; a misspelt gold), and 13 rows have no single
  right answer ("Who was born November 27 1967?", "Where is Belle Isle located?") or a free-form gold. 10 % of PARETO
  cannot be scored by any program; the ceiling is about 90 %, not 100 %.
- HoVer: the dead rows are genuine. Almost all are a bridge document the program never retrieves, an entity the claim
  does not name (Shanghai, Mick Jagger, Claude Simon), sometimes one it does ("Neymar", "Forbes"). One gold title keeps
  an HTML entity ("Percy Jackson &amp; the Olympians") and can never match.
- IFBench: all three rows combine "repeat the request word for word, nothing before it" with "wrap the whole response
  in quotation marks", which no response can satisfy.

Fixed rule: on HotpotQA at least half of the dead rows are item defects (83 %), so the reporter consumer ships a
defect list (`a1_labels.json`) and the next node tests selection on PARETO without those rows. On HoVer the dead rows
are real program failures (retrieval of an unnamed bridge entity), a target for the program, not for the map.

### A2 — selection on PARETO without the defect rows (plan and fixed rule, child of A1)

Question: does leaving A1's defect rows (labels F and I) out of the validation mean change which program GEPA returns?
Design (`ps.py` mode `cleansel`, `cleansel.py`, no model call): every saved GLM GEPA state on HotpotQA and HoVer with 300
PARETO rows (as `build_taskmaps.py` keeps them), pick by the mean over all rows vs over the clean rows; for the G3
plain runs, whose every candidate P2 read on DEV300, the DEV300 of both picks. Rule (fixed in `cleansel.py` before any
number was seen): the defect list enters the evaluator iff the returned program changes in ≥ 20 % of the saved runs of
a task, or the DEV300 of the G3 plain pick changes by ≥ 1 pp; otherwise it is reporting-only. Note: the replay's
counting code was dry-run locally on the saved matrices before the node, which showed no changed pick; the node is
the record.

### A2 — result (run dba8e2f3, node b0882282, 0.5 min, $0): **REPORTING ONLY**

| task | defect rows | clean ceiling | saved runs | returned program changed | G3 plain pick, DEV300 |
|---|---|---|---|---|---|
| HotpotQA | 30 | 90.0 % | 18 | 0 | 21 → 21, 78.33 → 78.33 |
| HoVer | 2 | 99.3 % | 6 | 0 | 22 → 22, 69.33 → 69.33 |

No candidate solves a defect row, so leaving the rows out rescales every candidate's mean by the same factor and the
argmax cannot move. The defect list changes what a score means, not which program wins: HotpotQA's best programs
(about 77 % on PARETO) sit at about 86 % of what is scorable (77 / 90), and half of their remaining failures are rows
no program can pass. It ships with the reporter consumer (`TaskMap.ceiling` plus the labels), not with the evaluator.

**2026-12-05, P5a run 40725f57: infrastructure failure, no answer.** At 02:18, after 109 min, the refusal guard
stopped P5a: wafer/us answered 50 calls in a row with HTTP 429 (rate limit) during a burst that lasted about 25
minutes. No example was scored zero by it (the client retries a 429; the run log has no rate-limit failure); the
guard, written for HTTP 402 "no credits", treated a transient limit as a refusal. Fixed in the harness before the
relaunch: the proxy retries a 429 itself (up to six times, backoff 2-60 s, the count kept in the ledger), and the
guard stops a run only on 401/402/403 streaks or after 20 minutes without a single successful call. P5a is relaunched
unchanged; P5b (same burst, still running) was not stopped.

### P5b — result (run e0bab3e2, node a5a48500, 3.4 h, $4.19): **REJECT** (by the DEV bound on HotpotQA)

From the run's result block (baseline: G3 plain, same budget, seed and settings):

| | HotpotQA | HoVer |
|---|---|---|
| best PARETO score (baseline) | 77.67 % (76.33 %): d **+1.34 pp** | 72.33 % (69.33 %): d **+3.0 pp** |
| anytime mean over the budget | +2.05 pp | −0.12 pp |
| acceptance of proposals (baseline) | 36 % (44 %) | 27 % (37 %) |
| minibatch rows dead / hard (baseline) | 0 / 38 % (5.9 / 22 %) | 0 / 44 % (8.5 / 34 %) |
| DEV300, returned − baseline's, both read here | −1.0 pp [−4.33, +2.0] | +3.33 pp [−1.33, +7.67] |

Mean d = +2.17 pp ≥ +1.0 and d ≥ −1 on each task, but the DEV lower bound on HotpotQA is −4.33 < −3: **REJECT** by
the fixed rule. Reading: the mechanism works as built (no dead rows, about twice the hard rows). The proposals are
accepted less often (a minibatch with a hard row is harder to beat), yet both runs end with a better best PARETO
score. On DEV it is −1.0 on HotpotQA and +3.3 on HoVer, both inside one-seed noise; the reject comes from the width of
the HotpotQA interval, not from a measured loss. Not adopted as the default.

### P5a — result (run 53305fef, node 1a5e2cb8, 2.6 h, $4.24; with the stopped first run $6.91): **REJECT** (by the DEV bound on HoVer)

| | HotpotQA | HoVer |
|---|---|---|
| best PARETO score (baseline) | 78.67 % (76.33 %): d **+2.34 pp** | 69.33 % (69.33 %): d **0.0 pp** |
| anytime mean over the budget | +2.24 pp | −1.65 pp |
| acceptance of proposals (baseline) | 47 % (44 %) | 39 % (37 %) |
| minibatch rows dead (baseline) | 0 (5.9 %) | 0 (8.5 %) |
| DEV300, returned − baseline's, both read here | +1.0 pp [−2.33, +4.33] | −1.33 pp [−6.0, +3.33] |

Mean d = +1.17 pp, d ≥ −1 on each task, but the DEV lower bound on HoVer is −6.0 < −3: **REJECT**.

### Round P5: both arms REJECT; the scientific stop applies

| node | mean d best PARETO | d per task | DEV d per task | verdict |
|---|---|---|---|---|
| P5a (no dead rows) | +1.17 pp | +2.34 / 0.0 | +1.0 / −1.33 | REJECT (HoVer DEV bound) |
| P5b (no dead rows, ≥ 1 hard row) | +2.17 pp | +1.34 / +3.0 | −1.0 / +3.33 | REJECT (HotpotQA DEV bound) |

Over the four whole runs the sampler ends with a better or equal best PARETO score than G3 plain every time (mean
+1.67 pp), and the DEV differences of the returned programs average +0.5 pp, between −1.33 and +3.33, every interval
containing zero. Two readings are consistent with this: a small real gain of a point or two, or none. With one seed
and 300 DEV rows the paired interval is about ±3.3 pp wide, so a −3 pp non-inferiority bound fails on noise alone in
a sizeable share of runs; this round's rule could not have separated a 1-2 pp gain from zero. With P2 (STOP), P5a and
P5b, three consecutive nodes of this line failed their rules: by the orx stopping rule this line stops here.
What the library keeps from it: `make_fixability_sampler` stays available (P1's randomized evidence holds; it never
hurt the best PARETO score), not the default.

## Round N (2026-12-05): GLITCHMAP as the outcome-grounded layer under failure taxonomies

The independent review `docs/GLITCHMAP-VERDICT-FABLE-20261205.md` (Fable 5.2, on the owner's command) re-derived the
round above and moved the project from "a consumer that makes GEPA better" to "the measured layer AdaMAST lacks":
fate (will this failure be fixed?) from the row's history, and AdaMAST's codes taken as input and certified against
outcomes. Its corrections to earlier claims (P1 has no null arm; the AdaMAST −1.28 pp figure; the P5 rule's power)
are recorded there, §5.5. Three nodes, at most $15 in all; the kill criterion is §5.4 of the review.

### N2 — P1-null: is "fixability" repair or re-roll? (plan and fixed rule, before the run)

P1 showed that a failure on a hard row is "repaired" 5–8× more often than one on a dead row, but it had no null arm:
a plain re-read of the same parent also flips hard rows often (the review's x3c: ≈ 17 % on 5 hard rows).

Design: P1's harness unchanged (`repair.py`, the same G3 plain parents, the same carried-map classes from
`taskmap_<ds>_p1.json`, coin-flip dead / hard arms), 300 proposals per arm per task (P1: 200), plus one step: after
the child, the **unchanged parent is read again on the same 3 rows** (dspy and proxy caches are off, so it is a fresh
sample). For every row the parent failed, the child's outcome and the re-read's are paired; d(class) = repair(child)
− flip(re-read). Bootstrap over proposals.

Power, computed before the run: P1 had 239 / 307 failed hard rows at 200 per arm, so ≈ 360–460 at 300; with repair
≈ 30 % and flip ≈ 20 % the paired interval is about ±6 pp. A true d of 10 pp passes with probability ≈ 0.85, a true
d of 0 passes the 5 pp clause with < 3 %.

Decision rule (fixed before the run):
- **REPAIR** iff on both tasks d(hard) ≥ 5 pp, its 95 % lower bound > 0, and d(hard) ≥ 2 × d(dead).
- Otherwise **FLIP PREDICTION**: P1's claim is reworded everywhere ("a failure on a hard row flips one time in
  three; most of it is re-roll"), and the proposer consumer is closed for good.
- Either answer defines the `flaky` vs `program-dependent` split of the fate layer.

### N1 — AdaMAST's codes against the map's fate class, on the same failures (plan and fixed rule, before the run)

Question: do AdaMAST's codes tell failures from passes, and do they predict a failure's fate as well as the row's
history does?

Design (`fatejudge.py`, no task-model call):
- **Traces.** The 200 base-program rollouts the accepted GLM AdaMAST taxonomies were generated from (PARETO ids
  100..299, `results/xm-20261130/tax/<ds>/adamast-traces.jsonl`; HotpotQA, HoVer, IFBench; κ 1.00 / 0.89 / 0.91 by
  AdaMAST's own gate). They are the taxonomy's own training traces, which favours AdaMAST.
- **Codes.** The stock judge of the GEPA team's package (`failure_taxonomy.LLMFailureJudge`: the same prompt and
  parsing as the xm `adamast` arm, score-blind), GLM 5.3 Flash at its stock sampling, **read twice** per trace.
  AdaMAST's partition of a failure = the first code of read 1, "none" if no code.
- **Fate.** Unit = (row, saved GEPA run) where the run's seed program fails the row; outcome = that run's best program
  solves it (`gepa_fates.json`, six xm runs per task, as in G6).
- **Class.** The row's solve rate over every candidate of the other saved GLM GEPA runs of the task (RIDER server
  states, disjoint from the six fate runs): dead ≤ 5 %, hard ≤ 50 %, easy above.
- **Statistic.** ε² of the outcome on the partition (as G6), bootstrap over rows (2,000).
- **Per code.** (i) lift P(fire | fail) − P(fire | pass) on the 200 traces, (ii) P(fire | pass), (iii) Cohen's κ read 1
  vs read 2, (iv) incremental ε² of class × fire over class on the fate units.
- **Reported, not in the rule.** AUC of the class rate vs the number of codes; codes on A1's labelled dead rows.

Dry run on synthetic codes (random codes, more often on failures): the statistics and the verdict compute on all
three tasks; the class rows match the review's x7 order of magnitude (ε² 0.3–0.7).

Decision rule (fixed before the run), checked in this order:
- **MERGE** iff GLITCHMAP WINS and on ≥ 2 tasks at least one code passes all four of (i) lower bound > 0, (ii) ≤ 5 %,
  (iii) κ lower bound ≥ 0.6, (iv) lower bound > 0. AdaMAST's certified codes then become the MODE layer.
- **GLITCHMAP WINS** iff on ≥ 2 tasks ε²(class) − ε²(AdaMAST) has a bootstrap lower bound > 0, and AdaMAST's
  false-fire on passing rollouts (read 1, pooled over the three tasks) is ≥ 15 %.
- **ADAMAST HOLDS** iff ε²(AdaMAST) ≥ ε²(class) − 0.02 on ≥ 2 tasks.
- **INCONCLUSIVE** otherwise.

What follows from each verdict:
- MERGE or GLITCHMAP WINS → N3 runs: the same comparison on tool-using tasks.
- ADAMAST HOLDS, or INCONCLUSIVE twice → GLITCHMAP freezes at 2.1 as an instrumentation library.

### N1 — result (run 930b3ef4, node 91cead5d, 5.5 min, $0.37): **GLITCHMAP WINS**

| | HotpotQA | HoVer | IFBench |
|---|---|---|---|
| traces judged (pass / fail); judge failures read 1, 2 | 198 (112 / 86); 0, 2 | 197 (94 / 103); 1, 2 | 198 (154 / 44); 1, 1 |
| AdaMAST fires on **passing** rollouts, read 1 / 2 | **36.6 %** / 34.8 % | **88.3 %** / 88.3 % | **26.0 %** / 24.7 % |
| AdaMAST fires on failing rollouts, read 1 / 2 | 47.7 % / 46.5 % | 93.2 % / 93.2 % | 68.2 % / 61.4 % |
| fate rows / pairs (best program solves) | 113 / 500 (48.2 %) | 139 / 583 (44.9 %) | 77 / 273 (44.0 %) |
| ε² fate class (dead / hard / easy) | **0.720** | **0.327** | **0.315** |
| ε² AdaMAST first code | 0.019 | 0.053 | 0.019 |
| class − AdaMAST [95 % bootstrap over rows] | +0.701 [+0.569, +0.777] | +0.274 [+0.147, +0.348] | +0.296 [+0.120, +0.365] |
| AUC: class rate / number of AdaMAST codes (reported) | 0.979 / 0.461 | 0.868 / 0.437 | 0.854 / 0.493 |
| codes passing (i)–(iv) | none | none | none |

False-fire pooled over the three tasks: 45.6 % (≥ 15 %). The class beats AdaMAST's partition with a lower bound above
zero on all three tasks: **GLITCHMAP WINS**. No code passes all four certification criteria on any task, so not MERGE.

What the per-code table shows (codes with ≥ 8 fires):
- **Discrimination.** Only a few codes fire more on failures than on passes with a lower bound above zero: HoVer
  C.2 and A.4, IFBench A.8 and A.9.
- **Specificity.** Every frequent code also fires on 5–69 % of passes. HoVer's C.3 fires on 69 % of passes, and
  more often on passes than on failures.
- **Stability.** Test–retest κ ranges from 0.21 to 1.0. Only HoVer C.2 and IFBench A.7 have a lower bound ≥ 0.6.
- **Fate.** No code adds information on top of the fate class.
- **Item defects.** On A1's labelled dead rows, AdaMAST fires on 3 of 12 gold-format defects and 4 of 10 ill-posed
  items on HotpotQA. It does not separate item defects from model failures.

Caveats:
- The traces are the taxonomy's own training traces, which favours AdaMAST.
- The judge is GLM, as in the xm runs. The paper's results use frontier judges.

Next by the rule: N3, the same comparison on tool-using tasks.

### N3 — the same comparison on tool-using tasks (plan and fixed rule, before the run)

Question: does N1 hold where AdaMAST was built to work, on agent trajectories with tool calls?

Design (`fatetools.py`; GLM 5.3 Flash on wafer/us for every role):
- **Tasks.** ToolHop (ReAct over tools, 50 PARETO rows) and BFCL multi-turn (function calls against stateful APIs,
  49 rows). These are RIDER's saved GLM GEPA runs on tool-using tasks: 2 and 3 runs respectively. τ²-bench has no
  second GLM run.
- **Harvest.** The base program on every PARETO row, three reads, traces segmented as in xm's harvest. Ids are
  `uid#r<read>`.
- **Taxonomy.** Stock AdaMAST generation on those traces (`adamast_gen.py`, the stock protocol). Whatever status its
  gate returns is used and reported.
- **Judge.** The stock judge, twice per trace.
- **Fate.** Unit = (row, run) where the saved run's seed program fails the row; outcome = that run's best program
  solves it; class rate = solve rate over the candidates of the other runs (the review's x7c).
- **AdaMAST predictor.** Mean number of distinct codes over the row's base rollouts.
- **Alignment check.** Correlation of the base pass rate with the saved seed scores. A task below 0.3 is NO ANSWER.

Known before the run: the class-rate AUC is a replay of saved data (the review's x7c: 0.800 and 0.966 on 68 and 21
pairs). A dry run with synthetic codes gives pooled AUC 0.844 [0.733, 0.927] on 89 pairs and 46 rows. The paid part
decides only the comparison with AdaMAST. With 46 rows the interval of the difference is about ±0.14.

Decision rule (fixed before the run; pooled over aligned tasks; bootstrap over (task, row)):
- **HOLDS** iff AUC(class rate) ≥ 0.75 with a lower bound > 0.65, and AUC(class) − AUC(AdaMAST) has a lower
  bound > 0.
- **KILL** iff AUC(class rate) < 0.70: GLITCHMAP freezes at 2.1.
- **INCONCLUSIVE** otherwise.

### N2 — result (run 1992c0e7, node e6e82a04, 114 min, $3.29): **FLIP PREDICTION** by the rule — but the proposer does repair

| | HotpotQA | HoVer |
|---|---|---|
| failed hard rows: child repairs / parent re-read flips | 33.2 % / 17.6 % (n 359) | 26.4 % / 13.0 % (n 440) |
| **d(hard)** = proposer's own share [95 % CI] | **+15.6 pp [+9.9, +21.5]** | **+13.4 pp [+9.0, +18.2]** |
| failed dead rows: child / re-read | 9.5 % / 1.6 % (n 888) | 3.4 % / 2.5 % (n 873) |
| d(dead) | +7.9 pp [+5.5, +10.3] | +0.9 pp [−0.6, +2.5] |
| d(hard) ≥ 2 × d(dead) | **no: 15.6 vs 15.76** | yes |
| ratio hard / dead as P1 computed it | 3.5 [2.6, 4.8] | 7.7 [5.3, 12.3] |

Verdict under the fixed rule: **FLIP PREDICTION**. HotpotQA misses the third clause by 0.16 pp.

What the numbers say, read plainly:
- **The repair is real.** On hard rows GEPA's proposal repairs 13–16 pp more failures than a plain re-read of the
  same parent, on both tasks, with lower bounds of +9 pp.
- **About half of P1's raw rate is re-roll.** A re-read alone flips 13–18 % of failed hard rows.
- **On HotpotQA the proposer also fixes 8 pp of dead rows.** A1 showed that most of HotpotQA's dead rows are gold
  format artefacts (full names, units), which an instruction change can satisfy. On HoVer, whose dead rows are
  genuine retrieval misses, the dead-row repair is zero. That is why the HotpotQA ratio fails: dead rows are not
  all unfixable there; item-defect rows are fixable by format.

Consequences:
- P1's claim is reworded: "a failure on a hard row is repaired by a GEPA proposal 26–33 % of the time, against 13–18 %
  for a plain re-read; the proposer's own share is +13–16 pp".
- The proposer consumer stays closed: the P5 sampler test already showed the effect does not reach DEV at one seed.
- **The fate layer gets its `flaky` class from data.** A re-read alone flips 13–18 % of hard failures and 2–3 % of
  dead ones. That is the noise floor any repair claim has to clear.

### N3 — result (run 156a5909, node dd5f0b68, 59 min, $1.09): **HOLDS**

| | ToolHop | BFCL multi-turn |
|---|---|---|
| base rollouts judged, pass rate | 149, 57.7 % | 142, 78.2 % |
| AdaMAST taxonomy (stock gate, GLM) | accepted, 16 codes, κ 0.95 | accepted, 32 codes, κ 1.00 |
| AdaMAST fires on **passing** rollouts / failing | **98.8 %** / 96.8 % | **85.6 %** / 83.9 % |
| mean distinct codes per passing / failing rollout | 2.19 / 2.34 | 1.54 / 1.72 |
| any-code test–retest κ | 0.56 | 0.58 |
| alignment of row order (corr) | 0.63 | 0.74 |
| fate pairs; AUC class rate / AUC AdaMAST | 68; 0.800 / 0.546 | 21; 0.966 / 0.322 |

Pooled over 89 pairs and 46 rows:
- AUC of the class rate: **0.844 [0.734, 0.927]**.
- AUC of AdaMAST: 0.487.
- Difference: **+0.357 [+0.191, +0.516]**.

**HOLDS.** On agent trajectories AdaMAST's accepted taxonomies fire on almost every rollout, passing or failing. The
most frequent codes fire as often on passes as on failures:
- ToolHop C.2: 83 % of passes, 78 % of failures.
- ToolHop A.3: 72 % of passes, 62 % of failures.

Its gate accepted them at κ 0.95–1.00, because the gate measures agreement between annotators, not validity against
outcomes.

## Round N — outcome ($4.77 of the $15 cap)

| node | verdict | headline |
|---|---|---|
| N1 | **GLITCHMAP WINS** | ε² of fate: class 0.72 / 0.33 / 0.32 vs AdaMAST 0.02 / 0.05 / 0.02; AdaMAST fires on 46 % of passing rollouts |
| N2 | FLIP PREDICTION (missed by 0.16 pp) | the proposer's own repair on hard rows is +13–16 pp beyond a re-read; half of P1's raw rate was re-roll |
| N3 | **HOLDS** | on tool-using tasks: AUC 0.84 vs 0.49; AdaMAST fires on 86–99 % of passing rollouts |

The review's position holds on both question-answering and tool-using tasks. **GLITCHMAP is the outcome-grounded
layer that failure taxonomies lack.**
- The row's history (FATE) predicts which failures an optimizer will fix: AUC 0.84–0.98.
- AdaMAST's validated-by-agreement codes do not: AUC 0.32–0.55. They fire on 26–99 % of passing rollouts.
- No AdaMAST code passed outcome certification on any of the five tasks.

The kill criterion of the review (§5.4) is not met. The next work is building this layer into the library:
- FATE classes from a TaskMap, with the re-read noise floor from N2;
- a taxonomy referee that certifies any external code list against outcomes (lift, pass-fire, test–retest,
  incremental validity), as N1 did for AdaMAST.

## Corrections to earlier entries (from the review of 2026-12-05, §5.5)

Earlier entries are left as written. These readings replace them:
- **PS0–PS4, AdaMAST enricher.** −1.28 pp [−2.82, −0.06] should be read as no effect where it acted: −0.22 pp
  [−1.19, +0.62] (n 90). The pooled deficit comes from mutations where it injected nothing.
- **Luna arms.** The Luna-built AdaMAST taxonomy for HotpotQA was `review_required` (κ 0.159) by AdaMAST's own gate,
  and was used as returned.
- **P1.** "GEPA's proposer repairs a hard row one time in three" means a failed hard row's outcome flips one time in
  three. N2 measured the re-read share (13–18 %); the proposer's own share is +13–16 pp.
- **P5, "better or equal every time, +1.67 pp".** These are four dependent comparisons against two baseline draws,
  each under one run-to-run standard deviation.
- **P5, "three consecutive nodes failed".** The P5 rule could not pass at one seed: an A/A test passes it 10.9 % of
  the time. The line stops because the sampler's expected effect is +0.01 to +0.04 pp.

## Corrections after the second review (docs/GLITCHMAP-NEXT-FABLE-20261205.md, §7)

Round N's entries above stay as written. These readings replace them:
- **"The history predicts which failures an optimizer will fix" (outcome section).** The history rate predicts any later
  read of the row. A re-read of the seed is predicted about as well as an optimized program (AUC 0.85–0.88 vs
  0.85–0.98). The optimizer's own share is +18 to +58 pp on non-dead rows and +1 to +4 pp on dead ones.
- **"0 codes certified" (N1).** Criterion (iv) is failed even by an oracle failure detector, so it is no bar.
  `glitchmap.referee` now reports (iv) and gates only (i)–(iii) plus a minimum of 8 fires. Under (i)–(iii), five
  codes discriminate: HotpotQA C.2, HoVer C.2 and A.4, IFBench A.9 and A.8. HotpotQA C.2 misses only on its κ
  interval at 7 fires. Reproduced by `docs/round-n-data/reproduce_with_referee.py`.
- **"False-fire".** It should read "fires on passing rollouts". The frequent codes describe behaviour, not failure.
- **N3.** The judged traces come from another serving set-up than the saved runs: the ToolHop seed is 57.3 % fresh
  vs 32.0 % saved, and 5 of 12 dead rows pass fresh. On matched rows the AUC is 0.903 vs 0.460. Without the dead tier
  it is 0.66 [0.45, 0.84]. BFCL is 10 rows. `fate_of` no longer labels a row dead in one configuration as `defect`
  or `structural`; it labels it `dead_unconfirmed`.
- **N2, "missed by 0.16 pp".** At the observed effects the third clause passes 48 % of the time: a coin flip. The
  repair is measured on the rows the instruction was written from, so it is in-sample.
- **Cost.** The three nodes sum to $4.75, not $4.77.

## Standing rule from 2026-12-05: a rule is simulated before a node pays for it

Every node's plan quotes `glitchmap.power.rule_check` on its decision rule under three scenarios: null / A/A (pass
rate ≤ 5 %), the planned effect (power ≥ 80 %), and an oracle competitor (the rule must be passable at all). A
certification count quotes `RefereeReport.power` at its sample size. Two earlier rules failed this test after they
had cost money: P5's whole-run rule (A/A 10.9 %) and N1's criterion (iv) (failed by an oracle).

## Round R — the referee and the noise anatomy (plan, 2026-12-05)

The plan comes from docs/GLITCHMAP-NEXT-FABLE-20261205.md §5–6. The literature check is docs/LITERATURE-20261205.md.
- Cap: $12 for R2 + R1 + S1, on a new proxy (/root/glitchmap8, :8800). GLM 5.3 Flash on wafer/us.
- One seed.
- Kill criterion: R2 is TOO STRICT twice; or R1 is JUDGE-DEPENDENT **and** S1 is TASK-SPECIFIC; or the cap is reached.

### R2 — positive control for the referee (sibling of N1; `refctl.py`)

Question: does `glitchmap.referee` certify a code that does track outcomes?

Setup:
- **Data.** N1's 200 traces per task (HotpotQA, HoVer, IFBench).
- **Arm a.** The signatures G5 and G5r certified, executed on all 200 records. $0. In-sample for half A.
- **Arm b.** The stock AdaMAST judge and the accepted GLM taxonomy, as in N1. The trace ends with the metric's score
  and feedback, so the judge is score-aware. Two reads.
- **Arm c.** MAST's 14 modes (arXiv 2503.13657, paraphrased), judged as arm b. Reported only.
- **Criteria.** (i)–(iii) and at least 8 fires. (iv) is not computed.

Decision rule:
- **CALIBRATED** iff on at least 2 of the 3 tasks, arm a or arm b has at least one certified code.
- **TOO STRICT** otherwise. Then, once, (ii) becomes "upper bound of pass-fire ≤ 10 %" and (iii) becomes "κ ≥ 0.6,
  lower bound ≥ 0.4", before any other node reports a certification count.

Rule power (`glitchmap.power.certification_power`, 100 simulations at N1's sizes 88/112, 103/94, 44/154):
- A real code (sensitivity 0.30, pass-fire 0.02, κ 0.87) is certified 95 / 96 / 92 % of the time; at κ 0.74,
  57 / 67 / 57 %.
- A null code: 0 / 0 / 0 %.
- An oracle code ("the metric failed") is certified with certainty, so the rule is passable.

Cost: about 2,400 GLM judge calls, ≈ $0.8.

### R2 — result (run e38c8015, node 42415b36, 4.5 min, $0.58): **CALIBRATED** (3 of 3 tasks)

From the run's `=== GLITCHMAP SCREEN RESULT ===` block (certified codes per arm):

| task | a: G5/G5r signatures | b: AdaMAST + score-aware GLM judge | c: MAST + score-aware GLM judge |
|---|---|---|---|
| HotpotQA (88 fail / 112 pass) | 7 codes, pass-fire on any code 1 % | none (C.7: 33/0, lift +0.38, κ 0.71 [0.57, 0.84]: fails (iii) on its lower bound) | none |
| HoVer (105 / 95) | 6 codes, 0 % | none (any code fires on 52 % of passes) | none |
| IFBench (44 / 156) | 6 codes, 8 % | **A.9** (34/0, lift +0.79, κ 0.85 [0.73, 0.93]), **A.8** (32/6, +0.71, κ 0.82) | **FM-1.1**, **FM-3.3** |

What it says:
- The referee can say yes. On IFBench it certified two codes of an LLM judge (κ < 1, so (iii) was really tested),
  for AdaMAST's own taxonomy and for MAST's. So N1's "no code certified" is not an artefact of a rule nobody passes.
- Arm a certifies on every task, but it is the weak half of the control: its codes are deterministic (κ = 1 by
  construction) and were selected on these traces (in-sample for half A). Arm b's IFBench codes carry the result.
- On the QA tasks even a score-aware GLM judge fails, and it fails on (ii) and (iii): codes fire on passes (HoVer
  C.3 on 23 % of passes) and two reads disagree (HoVer C.4 κ 0.25). That is what R1 tests with a stronger judge.
- Rule power quoted before the run held: power 0.87–0.96 per arm, null 0.00–0.01.

### R1 — judge strength (child of N1; `judgestrength.py`; plan and fixed rule, before the run)

Question: is N1's "no AdaMAST code tracks outcomes" about agreement-gated taxonomies, or about the GLM judge?

Setup (docs/GLITCHMAP-NEXT-FABLE-20261205.md, node R1):
- **Data.** N1's 200 traces per QA task and N3's 150 / 147 traces on ToolHop / BFCL (N3's run directory). No task-model
  call; outcomes as saved. A0's saved judgments are checked against the traces (same ids, same outcomes) before use.
- **A0.** GLM taxonomy + GLM judge: N1's and N3's saved judgments, not re-run.
- **A1.** The same GLM taxonomy + GPT-6 Luna as the judge (the strong model this repository has used before; the
  owner's standing choice of diagnostic model), stock `LLMFailureJudge`, score-blind as in N1.
- **A2.** A Luna-built AdaMAST taxonomy + the Luna judge. QA tasks: the existing taxonomies
  (`results/xm-luna-20261202/tax/<ds>/adamast`; HotpotQA `review_required`, used as returned). Tool tasks: generated
  here by the stock generator on the same traces.
- **Referee.** R2's settings: pass-fire ≤ 5 %, κ lower bound ≥ 0.6, ≥ 8 fires; two reads.

Decision rule, on A2, in this order:
- **JUDGE-DEPENDENT** iff the pooled pass-fire (passing traces with any code, read 1) < 15 %, or a code is certified on
  at least 2 of the 5 tasks.
- **JUDGE-INDEPENDENT** iff the pooled pass-fire ≥ 15 % with a bootstrap lower bound ≥ 10 %, the any-code
  detector's failure AUC < 0.70 on at least 3 of 5 tasks, and at most one task has a certified code.
- **MIXED** otherwise, reported per task. A0 and A1 get the same summary, reported.

Rule power (`docs/round-r-data/r1_rule_power.py`, 300 simulations at the 564 passing traces; per-task certification
with R2's measured power 0.90 / null 0.03):
- a good strong judge (true pass-fire 8 %, a real code on 3 tasks): JUDGE-DEPENDENT 100 %;
- agreement without validity (pass-fire 25 %, no real code, AUC 0.60): JUDGE-INDEPENDENT 98 %, JUDGE-DEPENDENT 2 %;
- a borderline judge (15 %, one real code): DEPENDENT 53 %, INDEPENDENT 38 %, MIXED 9 % (the rule does not
  pretend to resolve it).

Cost: about 3,600 Luna judge calls at $0.0007–0.0013 plus two taxonomy generations ≈ $3–5; the proxy's $12 cap
covers the round.

### S1 — seed re-read panel (child of N2; `rereadpanel.py`; plan and fixed rule, before the run)

Question: is "the optimizer mostly stabilizes what the seed could do sometimes" (D1: 61–71 % of the gain on rows
flaky for the seed; a re-read also makes 35–58 % of the apparent fixes, on HotpotQA / HoVer / IFBench) general?

Setup:
- **Tasks.** The nine RIDER tasks with at least two saved GLM GEPA runs: AIME, BFCL, BIRD, GPQA, LCB, LiveBench,
  NatPlan, PUPA, ToolHop. Per task two runs, chosen by a fixed rule before any read: per seed label (s0, s1) the
  plain GEPA run with the most candidates; where only one seed exists, the GEPA-merge run is the second. The states
  and contracts are listed in the node's `node.json`.
- **Programs.** The seed (candidate 0) and each run's best candidate (argmax of the saved PARETO mean, as GEPA picks).
  The best programs were selected on these rows; the anatomy asks where their gain sits, not how large it is out of
  sample.
- **Reads.** Every PARETO row (601 rows): seed × 6, each best × 2 (4 best reads per row). Fresh calls, cache off,
  GLM 5.3 Flash on wafer/us, each task in its contract's own venv (math, LCB, BFCL). Pass = score ≥ 1.0 (full credit; PUPA and LiveBench have graded scores, the mean score
  is reported beside).
- **Statistics.** `glitchmap.anatomy.gain_anatomy` and `reread_share` per task and pooled over (task, row);
  `glitchmap.fate.drift` of the fresh seed against the saved seed rows; alignment = per-row correlation of fresh and
  saved seed pass rates (< 0.3: the task has no answer).

Decision rule, pooled over every aligned task (no selection on the sign of a task's gain: selecting positive tasks
makes an A/A panel look like stabilization):
- **NO ANSWER** iff fewer than 4 aligned tasks have a net gain > 0, or the pooled net gain's lower bound ≤ 0.
- **GENERAL** iff the flaky (stabilization) share's lower bound > 40 % and the re-read share's lower bound > 20 %.
- **NOT GENERAL** iff the flaky share's upper bound < 40 %.
- **MIXED** otherwise. Drift (|z| > 3) is flagged per task and reported; it does not change the verdict.

Rule power (`docs/round-r-data/s1_rule_power.py`, 60 simulations at S1's row counts; per row the seed's true pass
probability is 0 / uniform 0.15–0.85 / 1 at 30 / 35 / 35 %):
- A/A (best = seed): GENERAL 1.7 %;
- gain on never-solved rows only: GENERAL 0 %, NOT GENERAL 100 %;
- D1's size (flaky rows +0.25): GENERAL 100 %; half of it (+0.12): GENERAL 100 %.

Cost: about 6,000 GLM task calls; measured on a smoke before launch.

### R1 — result (run edabb540, node 6b5d1c26, 43 min, $3.92): **JUDGE-INDEPENDENT**

From the run's result block. Pass-fire = passing traces on which any code fires (read 1); AUC = the any-code
detector's failure AUC. No code was certified on any task in any arm.

| task (fail / pass) | A0 GLM tax + GLM judge | A1 GLM tax + Luna judge | A2 Luna tax + Luna judge |
|---|---|---|---|
| HotpotQA (88 / 112) | 37 %, AUC 0.56 | 39 %, 0.58 | 37 %, 0.58 (taxonomy `review_required`) |
| HoVer (105 / 95) | 88 %, 0.52 | 99 %, 0.51 | 80 %, 0.56 |
| IFBench (44 / 156) | 26 %, 0.71 | 31 %, 0.74 | 33 %, 0.77 |
| ToolHop (62 / 86) | 99 %, 0.49 | 90 %, 0.52 | 51 %, 0.65 |
| BFCL (32 / 115) | 86 %, 0.49 | 69 %, 0.48 | 30 %, 0.58 |
| **pooled pass-fire** | 61.8 % [LB 58.7] | 60.7 % [57.3] | **43.8 % [39.9]** |

Rule on A2: pooled pass-fire 43.8 % ≥ 15 % with lower bound 39.9 % ≥ 10 %; AUC < 0.70 on 4 of 5 tasks (all but
IFBench); no task with a certified code → **JUDGE-INDEPENDENT**. A0 and A1 meet the same rule.

What it says:
- A stronger judge and a stronger taxonomy builder do not make AdaMAST's codes track outcomes on these traces. Luna
  lowers the rate at which codes fire on passing runs (BFCL 86 → 30 %, ToolHop 99 → 51 %) and raises the AUC a
  little, but every code still fails pass-fire or test–retest. Best near-misses: IFBench A.3 (30/18, lift +0.57,
  pass-fire 11.5 %), ToolHop A.6 (23/11, +0.24, 12.8 %).
- With R2 this separates the two causes. The referee certifies when the judge sees the metric's verdict (R2, IFBench
  A.8 / A.9 with GLM). It certifies nothing when a score-blind judge, GLM or Luna, applies an agreement-accepted
  taxonomy. The gap is in what the taxonomy is accepted on (annotator agreement), not in the judge's strength.
- Limits: one judge family above GLM (GPT-6 Luna, not a frontier model); two reads; HotpotQA's Luna taxonomy was
  `review_required` and used as returned. R6 (a frontier judge, $6–15) is the owner's decision.
- Per Fable's plan: JUDGE-INDEPENDENT puts the paper's centre at "agreement is not validity", with the referee as the
  instrument, and makes R6 worth asking for.

### S1 — result (run 9914786f, node d775b54e, 79 min, $4.08): **GENERAL**

From the run's result block. Pass = full credit. "Saved best" is the PARETO mean the saved GEPA run recorded for its
best candidate (selected on these rows); "fresh" is this node's re-reads of the same programs.

| task | rows | seed → best (fresh) | net gain [95 % CI] | saved best | rows never / flaky / always | re-read share | seed drift (saved → fresh) |
|---|---|---|---|---|---|---|---|
| AIME | 45 | 0.511 → 0.528 | +0.017 [−0.050, +0.089] | 0.667, 0.822 | 7 / 32 / 6 | 0.93 | 0.544 → 0.511 |
| BFCL | 49 | 0.755 → 0.791 | +0.036 [−0.002, +0.073] | 0.898, 0.898 | 4 / 20 / 25 | 0.94 | 0.878 → 0.755 (z −3.6, flagged) |
| BIRD | 50 | 0.370 → 0.455 | +0.085 [+0.010, +0.153] | 0.56, 0.56 | 20 / 21 / 9 | 0.52 | 0.320 → 0.370 |
| GPQA | 45 | 0.667 → 0.683 | +0.017 [−0.054, +0.085] | 0.711, 0.733 | 4 / 22 / 19 | 0.78 | 0.633 → 0.667 |
| LCB | 80 | 0.579 → 0.537 | −0.042 [−0.085, +0.003] | 0.613, 0.537 | 18 / 33 / 29 | 1.14 | 0.556 → 0.579 |
| LiveBench | 121 | 0.621 → 0.684 | +0.063 [+0.024, +0.101] | 0.787, 0.855 | 23 / 57 / 41 | 0.74 | 0.645 → 0.621 |
| NatPlan | 50 | 0.837 → 0.880 | +0.043 [−0.007, +0.103] | 0.94, 0.92 | 0 / 24 / 26 | 0.82 | 0.880 → 0.837 (alignment 0.33) |
| ToolHop | 50 | 0.577 → 0.720 | +0.143 [+0.045, +0.247] | 0.56, 0.54 | 15 / 10 / 25 | 0.24 | 0.320 → 0.577 (z +4.6, flagged) |
| PUPA | 111 | — | — | 0.989, 0.973 | — | — | NO ANSWER: infrastructure (below) |

Pooled over the 8 aligned tasks (490 rows): net gain **+4.3 pp [+2.3, +6.5]**; 7 of 8 tasks positive; flaky
(stabilization) share **66.8 % [41.1, 98.6]** on the 44.7 % of rows the seed solves only sometimes; re-read share
**72.9 % [64.8, 81.7]**. Rule: gain LB > 0 and ≥ 4 positive tasks; flaky LB 41.1 % > 40 % and re-read LB 64.8 % > 20 %
→ **GENERAL**.

What it says:
- D1's anatomy holds outside the three QA tasks: about two thirds of a GEPA gain sits on rows the seed already solves
  sometimes. The flaky share's lower bound clears the 40 % line by 1.1 pp; the claim is "most", not "nearly all".
- The re-read share is higher than in D1 (73 % pooled vs 35–58 %): on these tasks a plain re-read of the seed produces
  about three quarters of what the optimized programs appear to fix. ToolHop is the exception (0.24): its gain sits on
  never-solved rows (98 % of it), and its seed drifted up by 26 pp since the saved runs (serving change, as in N3).
- Saved in-sample bests shrink on fresh reads: AIME 0.67 / 0.82 → 0.53, LiveBench 0.79 / 0.86 → 0.68, NatPlan
  0.94 / 0.92 → 0.88, LCB's best is below its seed. This is the winner's curse of 2610.09239 measured on our runs.
- Drift flagged on BFCL (seed −12 pp) and ToolHop (+26 pp); both arms were read fresh, so the anatomy is internal.
- **PUPA is an infrastructure failure, not a result**: its program and metric call an untrusted model and a judge
  (DeepSeek, from the contract) that this node did not wire through the proxy; every read scored 0. By the rule it
  is a NO-ANSWER task and drops out. Repair would be a separate node (≈ $0.3).

## Round R — outcome ($9.05 of the $12 cap)

- R2 CALIBRATED ($0.58), R1 JUDGE-INDEPENDENT ($3.92), S1 GENERAL ($4.08); smokes $0.47. No kill criterion fired.
- Both legs carry: (1) the referee certifies codes when they track outcomes and certifies none of an
  agreement-accepted, score-blind AdaMAST taxonomy, with GLM or Luna as judge; (2) a reflective prompt optimizer's gain
  sits mostly on seed-flaky rows, and a re-read of the seed makes most of its apparent fixes, on 8 RIDER tasks.
- Open: R6 (frontier judge, $6–15) is the owner's decision; PUPA repair; D3.2 (MORPHEN gain anatomy) and the chapter.
- proxy8 and bm25 stopped.

## D3.2 — MORPHEN's gain anatomy (no run, $0; `docs/round-r-data/d32_morphen_anatomy.py`, log beside it)

Question (docs/GLITCHMAP-NEXT-FABLE-20261205.md D3.2): is MORPHEN's gain over the optimizer's program new capability or
stabilization? Data: MORPHEN's saved per-item rows (1.0 / 1.1 forms; the 1.0 item rule has no fitted parameter)
on the PARETO rows of the seed-0 GEPA / MIPROv2 / SIMBA cells of the eight S1 tasks, joined by uid to S1's six fresh
seed reads (all 1,421 rows join). Gain = pass of MORPHEN's pick − pass of the program.

- Pooled: **+11.5 pp [+9.6, +13.6]**; the three optimizers alike (GEPA +10.8, MIPROv2 +11.3, SIMBA +12.5).
- **77 % [69, 85] of the net gain sits on the 45 % of rows the seed solves only sometimes.** Of the 200 rows MORPHEN
  rescues (program fails, pick passes), 150 (75 %) are seed-flaky, 33 (16 %) seed-never, 17 (8 %) seed-always; never
  rows are 19 % of all rows. Of the 36 regressions, 24 are seed-flaky.
- By task: AIME +30.4 pp, LCB +17.9, LiveBench +13.0, NatPlan +10.7, GPQA +6.7, BIRD +5.3, ToolHop +2.0, BFCL −3.1.
- Reading: MORPHEN, like the optimizer (S1), mostly makes the program do reliably what it could do sometimes. This is
  what a vote over agent forms is expected to do. It supports the dollar-matched self-consistency control that
  MORPHEN's final analysis already asks for (its Stage 1), and it limits a "new capability" claim to about a sixth of
  the rescues.
- Limits: the 1.0 / 1.1 forms, not 1.2; PARETO rows only (the rows S1 re-read); one seed.

## R6 — frontier judge (child of R1; `judgestrength.py` with `"rule": "r6"`; plan and fixed rule, before the run)

Question: R1 found no certifiable code with GLM or GPT-6 Luna as judge. Does a frontier-family judge change that?
Approved by the owner on 2026-12-05 ("Yes, run R6"), cap $15 outside the round's $12.

Setup (docs/GLITCHMAP-NEXT-FABLE-20261205.md, R6, narrowed to fit the cap):
- **Task: IFBench only.** It is the task where outcome-tracking codes exist (R2 certified A.8 / A.9 and FM-1.1 /
  FM-3.3 there with a score-aware judge) and where R1's Luna came closest (C.8: 8 fires on failures / 8 on passes,
  κ 0.83, missed pass-fire ≤ 5 % by one passing trace). A frontier judge has its best chance here, so this is the
  strongest single-task test of the claim. Fable's second task (HotpotQA, ≈ $9 more) does not fit under $15.
- **Data.** N1's 200 IFBench traces (44 fail / 156 pass), outcomes as saved; A0's saved GLM judgments checked against
  them (same ids, same outcomes).
- **Model.** `anthropic/claude-sonnet-5.5` ($2 / $10 per Mtok), Anthropic pinned, no extended thinking (as in PS5),
  through proxy9 (:8801, root /root/glitchmap9, cap $15). Sonnet is the frontier family's middle tier; Opus 5.5
  ($4 / $20) with its own taxonomy would cost about $20 and does not fit.
- **A2 only.** A Sonnet-built AdaMAST taxonomy (stock generator, stock agreement gate, on the same 200 traces, so
  taxonomy and traces match as in R1's A2) + the Sonnet judge, score-blind, two reads. A1 (GLM taxonomy + Sonnet judge)
  is skipped to fit the cap; R1 showed A1 and A2 agree. A0 is reported beside it.
- **Referee.** R2's settings: pass-fire ≤ 5 %, κ lower bound ≥ 0.6, ≥ 8 fires.

Decision rule, on A2, in this order (`judgestrength.verdict_one`):
- **FRONTIER-DEPENDENT** iff a code is certified with a lift lower bound ≥ 0.10, or the pass-fire (passing traces
  with any code, read 1) < 15 %.
- **MIXED** iff a code is certified, but only with a lift lower bound < 0.10 — no more than a Luna-like judge reaches
  by chance (below).
- **FRONTIER-INDEPENDENT** iff no code is certified and the pass-fire has a bootstrap lower bound ≥ 10 %.
- **MIXED** otherwise.
- The any-code AUC is reported, not gated: on one task it cannot separate "codes track outcomes" from "codes fire on
  most failures and many passes", which the referee's criteria already separate. (R1's three-of-five AUC clause has no
  one-task analogue.)

Rule power (`docs/round-r-data/r6_rule_power.py`, 200 simulated 12-code taxonomies at 44 / 156, through
`glitchmap.referee` itself; log beside it):
- The first draft of the rule counted any certification as DEPENDENT. Its simulation labelled a judge exactly like
  R1's Luna (code by code, as measured on IFBench) DEPENDENT 30 % of the time: Luna's C.8 sits one passing trace
  above the pass-fire line. The lift floor was added before any R6 money was spent.
- Final rule, P(DEPENDENT / INDEPENDENT / MIXED):

| scenario | DEPENDENT | INDEPENDENT | MIXED |
|---|---|---|---|
| good: 2 real codes (30 % / 2 %, κ 0.87) + 10 rare noise codes | 97.5 % | 0 | 2.5 % |
| good-noisy: 1 real code + 11 frequent noise codes (12 % / 5 %) | 75.5 % | 10 % | 14.5 % |
| borderline: 1 weak code (20 % / 3 %, κ 0.75) + 11 frequent | 14 % | 42 % | 44 % |
| independent: 12 frequent codes, none real | 0.5 % | 74.5 % | 25 % |
| luna-replay: R1's Luna on IFBench, code by code | 5.5 % | 70 % | 24.5 % |

  A DEPENDENT verdict is strong evidence for a good judge; INDEPENDENT rules out a judge with one clear real code
  (≤ 10 %), not a borderline one.

What follows:
- FRONTIER-INDEPENDENT → §4 of the chapter holds for a frontier-family judge on the task most favourable to it.
- FRONTIER-DEPENDENT → §4 becomes "agreement is not validity for judges below Sonnet 5.5", and the referee is "a test
  that a frontier judge passes and weaker judges fail".

Cost: one Sonnet AdaMAST generation on 200 traces ($5.23 in PS5) + 400 judge calls at about 5–6k input / 300–600
output tokens ≈ $0.016 each ≈ $6.5. **≈ $12, cap $15.**

### R6 — result (run 29af36f6, node 29f04547, 65 min, $15.14): **DEPENDENT ruled out; INDEPENDENT vs MIXED open**

- **The cap cut the second read short.** Sonnet's AdaMAST generation cost $6.90 (553 calls); judge calls cost $0.027
  each, not the $0.016 estimated. The proxy's $15 cap stopped read 2 after 98 of 200 traces (judge failures
  [2, 102]). The node's result block therefore has 98 rollouts with both reads (13 fail / 85 pass), not 44 / 156,
  and its rule output (FRONTIER-INDEPENDENT on 98 rollouts) is below the power the rule was simulated at. It is not
  taken as the answer.
- **The Sonnet taxonomy did not pass AdaMAST's own agreement gate**: status `review_required`, final Fleiss κ 0.52
  [0.41, 0.64] against the 0.75 target (κ history 0.85, 0.97, 0.42, 0.72, 0.52). 28 codes. Used as returned, as R1
  used Luna's HotpotQA taxonomy.
- **The full read 1 settles most of it** (`docs/round-r-data/r6_read1_complete.py`, log beside it; $0). The referee
  computes lift, pass-fire and the fire count on read 1 only; read 2 enters only through κ. On all 198 traces with a
  read 1 (43 fail / 155 pass):
  - pass-fire **33.5 %** (lower bound 25.8 %), fail-fire 79.1 %;
  - the frequent codes fail pass-fire: C.7 29 / 34 (pass-fire 21.9 %), B.1 19 / 25 (16.1 %), C.4 10 / 17 (11.0 %),
    A.11 10 / 8 (5.2 %);
  - only two codes pass lift, pass-fire and the fire count, so only κ on a full read 2 could certify them:
    **B.3** (9 / 7, lift +0.164 [+0.044, +0.297], pass-fire 4.5 %) and **C.5** (7 / 1, lift +0.156 [+0.053, +0.277],
    pass-fire 0.6 %).
  - Both lift lower bounds are below the rule's 0.10 floor. **So FRONTIER-DEPENDENT is ruled out on the full
    data**: even with κ passing, either code gives MIXED. Without it the verdict is FRONTIER-INDEPENDENT.
- A0 (GLM taxonomy + GLM judge) on the same traces: pass-fire 26 %, no code certified (A.9 and A.8 fail pass-fire and
  κ), as in N1.
- **Reading.** A Sonnet 5.5 judge with its own taxonomy, score-blind, on the task most favourable to it, behaves
  like GLM and Luna: its codes fire on a third of passing runs, and no code tracks outcomes strongly enough to count
  as DEPENDENT. The remaining question is whether two rare, weakly separating codes (B.3, C.5) are also stable on a
  re-read. Finishing read 2 on the 102 traces it missed would settle INDEPENDENT vs MIXED for about $2.8 more, over
  the approved $15; it is the owner's call.
- proxy9 stopped.

### R6b — completing R6's reads (child of R6; plan and rule, before the run)

Approved by the owner on 2026-12-06 ("Да, дочитать"), about $2.8 over R6's $15; proxy10 (:8802, root
/root/glitchmap10, cap $3.5). Same traces, same Sonnet taxonomy (R6's, committed in `docs/round-r-data/r6/`), same
judge settings. Only the reads missing from R6's `judgments.jsonl` are judged (read 1: 2 traces, read 2: 102). The
missing reads are taken hours after the rest; each read is an independent judge call with the same prompt and model,
so this does not change what κ measures. Rule: R6's (`verdict_one`, lift floor 0.10), on all traces with both reads.
From R6's full read 1, DEPENDENT is already ruled out; R6b decides INDEPENDENT (B.3 and C.5 fail κ or another
criterion) vs MIXED (either is certified).

### R6b — result (run 0efef2bd, node c33b2f60, 2 min, $2.91): **MIXED** (R6 with both reads complete)

- Both reads now cover 198 of 200 traces (43 fail / 155 pass; judge failures [2, 2]).
- Pass-fire **33.5 %** (lower bound 25.8 %), fail-fire 79 %, any-code AUC 0.73. The frequent codes fail pass-fire:
  C.7 29 / 34 (21.9 %), B.1 19 / 25 (16.1 %), A.11 10 / 8 (5.2 %, κ 0.39).
- **One code is certified: C.5** "Refusal_Reasoning_Ignores_Residual_Format_Obligations" (a refusal that drops the
  task's other format obligations): 7 failures / 1 pass, lift +0.156 [+0.053, +0.277], pass-fire 0.6 %, κ 1.00. Its
  lift lower bound is below the 0.10 floor, so by the rule the verdict is **MIXED**, not DEPENDENT. B.3 fails κ
  (0.55 [0.29, 0.75]).
- A0 (GLM / GLM) on the same traces: no code certified, pass-fire 26 %.
- **Reading.** A Sonnet 5.5 judge with its own taxonomy, on the task most favourable to it, produces one narrow,
  stable code that tracks outcomes: it covers 7 of 43 failures (16 %), a specific refusal pattern. Everything
  frequent still fires on passing runs as often as with GLM or Luna. The rule's simulation gives MIXED to a
  Luna-like judge 24.5 % of the time and to a borderline good judge 44 %, so MIXED does not separate the two; it is
  a "partly". The chapter's claim narrows to: agreement-style taxonomies yield no frequent outcome-tracking code with
  any of the three judges; a frontier-family judge yields at most a narrow one. (The Sonnet taxonomy itself did not
  pass AdaMAST's agreement gate, κ 0.52; this is not leaned on.)
- R6 + R6b: $18.05. proxy10 stopped.

## D6 — the referee on a public annotated corpus (no model calls; plan and rule, before the outcomes are computed)

Question (docs/GLITCHMAP-NEXT-FABLE-20261205.md D6): does "agreement-style codes fire on passing runs and do not
track outcomes" hold on other people's traces, judged by other people's judge? This removes the "your judge, your
tasks" objection for free.

Corpus: **MAD** (MAST's dataset, `mcemri/MAST-Data` on Hugging Face, CC-BY-4.0): 1,642 multi-agent traces, each with
binary annotations for MAST's 14 failure modes by the MAST authors' LLM judge (one read). MAD carries no outcome
field, so outcomes are recovered only where a deterministic checker exists:
- **AG2 / MMLU** (GPT-4o-mini, 168 traces): question and options matched to `cais/mmlu`; pass = the final
  `\boxed{}` letter equals the key.
- **AG2 / GSM-Plus** (Claude, 193; GPT-4o, 30): question matched to `qintongli/GSM-Plus` (test + testmini); pass = the
  last `\boxed{}` number equals the answer (|Δ| < 1e-6). The 30 GPT-4o traces also carry their own `correct` field;
  the two are compared and the trace's own field wins.
- Traces that do not match a key, or have no parsable final answer, count as failures only if the run ended without
  an answer; otherwise they are excluded and counted. AG2 / Olympiad (expression answers), the code-generation and
  GAIA / SWE-bench / AppWorld traces (no recoverable outcome) are excluded.

Measures per configuration (system × model × benchmark), with `glitchmap.referee` and no retest (one read, so
criterion (iii) is untestable and nothing can be fully certified): per code lift with its bootstrap interval,
pass-fire and fire count; any-code pass-fire with a bootstrap lower bound; any-code AUC.

Rule per configuration with at least 20 passes and 20 failures:
- **CONTRADICTS** iff a code with ≥ 8 fires has pass-fire ≤ 5 % and a lift lower bound ≥ 0.10 (it tracks outcomes
  on its one read).
- **SUPPORTS** iff no such code and the any-code pass-fire ≥ 15 % with a bootstrap lower bound ≥ 10 %.
- **UNINFORMATIVE** otherwise (codes rarely fire on passes, but none tracks outcomes either).
Configurations with fewer than 20 passes or failures are reported descriptively. No pooling across systems.

### D6 — result (no model calls, $0; `docs/round-d6/`, logs beside the scripts): **UNINFORMATIVE** by the rule; no contradiction

- **Judge.** MAD's MAST codes come from the MAST authors' LLM annotator, OpenAI o1, validated against expert labels
  at 94 % accuracy and Cohen's κ 0.77; expert inter-annotator κ 0.88 (opened with `orx paper 2503.13657`). This is
  a taxonomy and a judge accepted on agreement, from another team, on other systems.
- **Outcomes recovered** (`d6_mad_outcomes.py`): AG2 / MMLU / GPT-4o-mini 133 pass / 25 fail (10 excluded: 5 with no
  boxed answer, 5 with no matching key); AG2 / GSM-Plus / Claude 158 / 9 (26 excluded, 20 of them GSM-Plus
  critical-thinking items with no numeric key); AG2 / GSM-Plus / GPT-4o 4 / 26 (their own `correct` field).
- **MMLU (the one configuration with ≥ 20 of each): UNINFORMATIVE.** Codes fire on 11.3 % of passes (lower bound
  6.0 %) and 20.0 % of failures; any-code AUC **0.54**, n-codes AUC 0.55; no code with ≥ 8 fires has a lift lower
  bound above 0 (the most frequent, 2.6, 4 fail / 8 pass, lift +0.10 [−0.04, +0.25]).
- **GSM-Plus / Claude (descriptive, 9 failures).** Codes fire on **40.5 %** of passes (lower bound 33.5 %) and 55.6 % of
  failures; AUC 0.58. 2.6 "reasoning-action mismatch" fires on 41 passes and 4 failures; 1.1 on 28 / 3; 3.3 on 23 / 4.
- **GSM-Plus / GPT-4o (descriptive, 4 passes).** A selected, mostly failing subset; 3.3 "incorrect verification"
  fires on 19 of 26 failures and none of 4 passes — too few passes to say anything about pass-fire.
- **Reading.** On the only configuration the rule can decide, an o1 annotator with κ 0.77 against experts produces
  codes almost unrelated to the outcome (AUC 0.54). Where passes dominate (GSM-Plus / Claude), the codes fire on two
  in five passing runs. Nothing contradicts the claim; MMLU does not support it in the strong form either, because
  the codes there rarely fire at all. Caveat: MAST's modes are meant as causes of failure in multi-agent
  conversations, and some (step repetition, reasoning-action mismatch) can occur in a run that still ends right; the
  referee's point is exactly that such a code is not a failure detector.

## Correction to S1 and D1 (2026-12-06, $0): the flaky share carried regression to the mean

Found while drawing the paper's figure. `glitchmap.anatomy.gain_anatomy` binned each row by the seed's reads and
measured the seed's mean with the same reads. A row binned "never" by its noisy reads then looks improved and a row
binned "always" looks regressed even when no program changed (regression to the mean). The net gain is unaffected; its
split by bin is not, and the flaky share was biased.

Fix (in the library, default from now on): `holdout=True` holds each seed read out in turn; the other reads bin the
row and the held-out read gives the seed's mean. The A/A check (`tests/test_anatomy.py`: "best" drawn from the seed's
own rate) shows the old estimator moving gain from "always" to "never" and the held-out one moving none.
`rereadpanel.py` keeps `holdout=False` pinned, as S1 ran.

Recomputed from saved reads, no model calls (`docs/round-r-data/s1_split_half.py`, `d1_holdout.py`, logs beside them):

| panel | flaky share, as reported (same reads) | flaky share, held out [95 % CI] |
|---|---|---|
| D1 HotpotQA (6 runs) | 61.0 % | **53.7 % [42.8, 65.6]** |
| D1 HoVer | 71.3 % | **64.0 % [54.2, 73.6]** |
| D1 IFBench | 71.3 % | **56.6 % [40.2, 72.6]** |
| S1 pooled, 8 tasks (490 rows) | 66.8 % [41.1, 98.6] | **44.9 % [11, 73]**; never-solved rows +2.75 of +4.30 pp |
| S1 without ToolHop | — | 58 % [8, 99] |

Sensitivity: binning S1 on 3 or 4 of the six seed reads (instead of 5) gives 35 % / 41 %; fewer reads move truly
flaky rows into never / always, so 45 % is the least attenuated held-out value.

What changes:
- **S1's verdict.** S1 stays answered as GENERAL under the estimator it ran with. Under the held-out estimator the same
  rule gives **MIXED** (flaky lower bound 11 % < 40 %, upper bound 73 % > 40 %). The claim "about two thirds of a GEPA
  gain is stabilization" is withdrawn. What holds: about half of the gain sits on rows the seed solves sometimes
  (54–64 % on the three QA tasks, 45 % pooled over eight RIDER tasks, where ToolHop's and BIRD's never-solved rows
  carry most of the rest).
- **Unchanged:** the net gains; the re-read share (73 % [65, 82] in S1, 0.35–0.58 in D1), which never bins on the seed's
  reads; the winner's curse; MORPHEN's D3.2 split (77 % [69, 85]), whose bins come from reads separate from the scores.

## Zero-cost checks requested by the venue review (2026-12-06, $0; `docs/round-r-data/zero_cost_checks.py`, log beside it)

The venue review (`docs/GLITCHMAP-VENUE-FABLE-20261206.md`, §3) asked for six checks on saved data. R1's and R2's
judgments were copied from their run directories into `docs/round-r-data/r1`, `r2` for this.

**1. Threshold sensitivity** (gap 5). Certified codes summed over tasks, per arm, as the pass-fire cap goes 5 → 10 →
15 % with κ lower bound ≥ 0.6, then the same with κ lower bound ≥ 0.4:

| arm | 5 % / 0.6 (the rule) | 10 % / 0.6 | 15 % / 0.6 | 5 % / 0.4 | 10 % / 0.4 | 15 % / 0.4 |
|---|---|---|---|---|---|---|
| A0 GLM taxonomy + GLM judge (5 tasks) | 0 | 0 | 0 | 0 | 0 | 1 |
| A1 GLM taxonomy + Luna judge (5) | 0 | 0 | 0 | 1 | 2 | 2 |
| A2 Luna taxonomy + Luna judge (5) | 0 | 1 | 2 | 0 | 3 | 5 |
| S Sonnet taxonomy + Sonnet judge (IFBench) | 1 | 1 | 1 | 1 | 1 | 2 |
| B AdaMAST + score-aware GLM judge (3 QA) | 2 | 2 | 2 | 6 | 6 | 7 |
| C MAST + score-aware GLM judge (3 QA) | 2 | 2 | 2 | 3 | 3 | 3 |

Loosening both thresholds threefold lets 0–5 codes per score-blind arm through (A2: IFBench A.3 / C.8, HotpotQA A.4,
HoVer C.4, ToolHop A.6; BFCL never), against 7 for the score-aware arm on three tasks. The zero is threshold-dependent
at the margin; the gap between score-blind and score-aware arms is not.

**2. Power per task** (200 simulated taxonomies; a real code at sensitivity 0.30, pass-fire 0.02): κ 0.87 → certified
95 / 93 / 94 / 93 / 75 % (HotpotQA / HoVer / IFBench / ToolHop / BFCL); κ 0.74 → 65 / 69 / 50 / 56 / 39 %; a null code
0–1 %. The rule is conservative: a moderately stable real code is missed about half the time on IFBench and BFCL.

**3. Positive control off the selection half** (gap 6). The G5 / G5r signatures were written from half A of their own
split and selected on half B. Re-certified on half A alone they certify as on B (HotpotQA 3 / 7 of 3 / 8 firing codes,
HoVer 3 / 4, IFBench 1 / 5; any-code pass-fire 0–8 %). Selection did not make them pass. They still read the metric's
feedback field, so arm a remains the weak half of the control; arm b (κ < 1, LLM judge) carries R2.

**4. Self-consistency from S1's reads** (gap 13; pass/fail vote, plug-in from the six seed reads; in-sample rows):
pooled seed 0.614, majority of 3 seed reads 0.626, of 5 0.631, GEPA's best program read once 0.657. Best − maj-5
= −0.026 [−0.054, −0.001]: on these rows the optimized program beats a five-call vote of the seed, by 2.6 pp. Per task
the vote is ahead on AIME, LCB and NatPlan, within 2 pp on BFCL and LiveBench, behind on GPQA (−2.7 pp), and far behind
where the seed is wrong consistently (BIRD 0.320 vs 0.455, ToolHop 0.550 vs 0.720).

**5. The re-read share as rates** (gap 10). On seed-failure reads the best program passes 0.364 of the time and another
seed read 0.265: the fix rate a re-read does not explain is **+0.099 [+0.062, +0.136]**. The ratio 0.729 [0.648, 0.817]
is r / a and can exceed 1 (LCB 1.14); its A/A reference (three seed reads as "seed", the other three as "best") is
1.067 [0.95, 1.21], i.e. a program no better than the seed sits near 1. The paper reports the two rates and the
difference, with the ratio beside them.

**6. Anatomy without the drift-flagged tasks** (gap 11; held-out bins). All 8 tasks: net +4.30 pp, flaky share 0.45
[0.11, 0.73]. Without BFCL and ToolHop (391 rows): net +3.11 pp, never +1.71, flaky +1.77, always −0.36, flaky share
0.57 [−0.10, 1.01]. The split is not stable enough to quote as more than "about half, with wide uncertainty".

Figure: `docs/paper/fig_codes.pdf` — every code of every arm (≥ 3 fires), fire rate on passing runs against failed runs,
certification region shaded; 148 score-blind codes (1 certified, Sonnet's C.5) and 46 score-aware codes (4 certified).

## E1 — is failure legible from the trace at all? (child of R1; `legibility.py`; plan and fixed rule, before the run)

Question (venue review, gap 1): R1's null has two readings. Either the agreement-accepted taxonomy is the problem, or
the outcome cannot be read from a score-blind trace at all, and no trace-only code could pass. E1 measures the ceiling.

Setup:
- **Traces.** R1's: N1's 200 base-program rollouts on HotpotQA, HoVer, IFBench; N3's 150 / 147 on ToolHop / BFCL. No
  task-model call.
- **Judge.** GPT-6 Luna through the proxy, reasoning effort medium, exactly as R1's A1/A2 judge; the same score-blind
  view (`_Trace.render()`, the trajectory only). No taxonomy. One question: the probability (0–100) that the run's
  final result gets full credit from the task's metric; the judge may use its own knowledge. Two reads per trace;
  an unparsable answer is asked again up to twice, then recorded as missing.
- **Measures.** Per task on read 1: legibility AUC (1 − p against failure) with a 2,000-draw bootstrap interval over
  traces; read-to-read Spearman; AUC of the two-read mean; mean p on passes and on failures; R1 arm A2's any-code AUC
  on the same traces for the comparison.

Decision rule (fixed now):
- Per task: **LEGIBLE** iff the AUC's lower bound ≥ 0.70; **ILLEGIBLE** iff its upper bound < 0.70; otherwise
  **UNRESOLVED**.
- Paper level: **TAXONOMY-DEFICIT** iff ≥ 3 of 5 tasks are LEGIBLE with R1 A2's any-code AUC below the legibility
  AUC's lower bound ("deficit tasks"); **TRACE-LIMITED** iff ≥ 3 of 5 tasks are ILLEGIBLE; **MIXED** otherwise,
  reported per task.
- What each changes in the paper: TAXONOMY-DEFICIT — the outcome is visible in the trace and the taxonomy does not
  capture it; the claim stands and gets a ceiling column. TRACE-LIMITED — the claim becomes "on these tasks no
  trace-only code can be valid"; the referee's null is about the traces, not the taxonomy. MIXED — per-task wording.

Caveat fixed in advance: a judge that knows the answer to a HotpotQA question can score the run without reading the
trajectory's reasoning. That is part of what "legible to a judge" means here, and the same judge model applied the
taxonomy in R1; it is stated, not corrected.

Cost: 897 traces × 2 reads ≈ 1,800 Luna calls; R1's Luna judge calls cost $0.0007–0.0013 → ≈ $1.5–2.5; proxy cap $3.5.
Workers: 5 tasks × 8 threads = 40 (≤ 48).

Rule power (`docs/round-r-data/e1_rule_power.py`, 200 simulations per scenario at E1's sizes, binormal judge scores
rounded to tens; log beside it). The first paper-level rule ("taxonomy below the ceiling on every LEGIBLE task") gave
TAXONOMY-DEFICIT only 60 % of the time when every task is clearly legible, because IFBench's taxonomy AUC (0.77) sits
near that ceiling (`e1_rule_power_v1.log`); it was replaced by the "≥ 3 deficit tasks" rule above before any spend.
- every task legible (true AUC 0.85): TAXONOMY-DEFICIT 100 %;
- every task borderline (0.75): MIXED 96.5 %, TAXONOMY-DEFICIT 3.5 %;
- every task illegible (0.55): TRACE-LIMITED 100 %;
- QA illegible (0.60), IFBench and tools legible (0.85): MIXED 53 %, TAXONOMY-DEFICIT 47 % (three deficit tasks are
  then real; the per-task table carries the split);
- legible (0.90) except IFBench at its taxonomy's level (0.77): TAXONOMY-DEFICIT 100 %.

Smoke (2 × 4 traces, $0.015) caught one defect: the judge tag did not end in "-judge", so the proxy routed the calls to
GLM; fixed (commit 8731307) and re-smoked on Luna.

### E1 — result (run d340e647, node d61baac3, 5.5 min, $0.97): **MIXED** — failure is only weakly legible from a score-blind trace

From the run's result block. Legibility AUC = AUC of (1 − the judge's probability of a correct result) against failure,
read 1, bootstrap 95 % interval; no answer was missing.

| task (fail / pass) | legibility AUC [95 % CI] | verdict | mean p(correct) on passes / failures | read 1 vs 2 Spearman | R1 A2 any-code AUC |
|---|---|---|---|---|---|
| HotpotQA (88 / 112) | 0.704 [0.633, 0.769] | UNRESOLVED | 0.99 / 0.85 | 0.72 | 0.584 |
| HoVer (105 / 95) | 0.547 [0.468, 0.628] | ILLEGIBLE | 0.55 / 0.51 | 0.65 | 0.562 |
| IFBench (44 / 156) | 0.746 [0.662, 0.829] | UNRESOLVED | 0.82 / 0.47 | 0.92 | 0.768 |
| ToolHop (64 / 86) | 0.672 [0.582, 0.755] | UNRESOLVED | 0.93 / 0.76 | 0.68 | 0.647 |
| BFCL (32 / 115) | 0.635 [0.526, 0.735] | UNRESOLVED | 0.70 / 0.58 | 0.75 | 0.582 |

Rule: no task LEGIBLE (no lower bound reaches 0.70), one ILLEGIBLE → no deficit tasks, fewer than 3 ILLEGIBLE →
**MIXED**. The two-read mean does not change the picture (AUC 0.565–0.775).

What it says:
- **A score-blind GPT-6 Luna cannot tell failed from passing runs well on any of the five tasks** when asked directly:
  the best ceiling is IFBench's 0.75, HoVer's is chance. The judge is confident almost everywhere (HotpotQA: 0.99 on
  passes, 0.85 on failures).
- **The taxonomy is at that ceiling on three tasks**: IFBench (any-code 0.77 vs 0.75), ToolHop (0.65 vs 0.67), HoVer
  (0.56 vs 0.55). Only on HotpotQA (0.58 vs 0.70) and, less clearly, BFCL (0.58 vs 0.64) does the direct question
  read more from the trace than the taxonomy's codes do.
- **Consequence for the paper.** The referee's null on these five tasks is mostly a ceiling of what a score-blind
  judge can read from the trace, not a defect specific to agreement-accepted taxonomies. "Agreement is not validity"
  survives as a measurement statement (agreement says nothing about whether codes track outcomes, and here they do not),
  but the causal sentence "the deficit lies in what the taxonomy is accepted on, not in judge strength" is withdrawn.
  R2's score-aware arm shows the other side: with the outcome in view, codes certify.
- Limits: one judge (Luna, effort medium); one prompt; HotpotQA's ceiling includes the judge's own world knowledge.
- Proxy11 stopped; no timer armed.

## E3 — where does the gain sit on rows the optimizer never selected on? (child of S1; `rereadpanel.py` with `"role": "DEV"`; plan and fixed rule, before the run)

Question (venue review, gap 3): S1 measured the gain anatomy on the PARETO rows both GEPA runs selected their best
program on, so its net gain carries the winner's curse and its anatomy has no out-of-sample number. E3 reads the same
saved programs on rows neither run ever saw.

Setup:
- **Tasks and programs.** S1's eight answering tasks (AIME, BFCL, BIRD, GPQA, LCB, LiveBench, NatPlan, ToolHop), the
  same two saved GEPA states per task, the same seed and best programs (S1's `node.json`, unchanged). PUPA stays out
  (S1's infrastructure failure; its repair is a separate node).
- **Rows.** DEV, the first as many rows per task as S1 read on PARETO (45 / 49 / 50 / 45 / 80 / 121 / 50 / 50 = 490).
  DEV is disjoint from FIT and PARETO on every task (checked on the server; the node asserts it again). DEV was used
  only for RIDER's reports, never for selection; TEST stays sealed.
- **Reads.** As S1: seed × 6, each best × 2; fresh calls, cache off, GLM 5.3 Flash on wafer/us through a new proxy
  (/root/glitchmap12, :8804, cap $6), each task in its own venv; pass = score ≥ 1.0.
- **Estimator.** Held-out bins from the start (`gain_anatomy(holdout=True)`, the correction of 2026-12-06).
- **Answer per task.** Out of sample there are no saved per-row scores, so S1's alignment check does not apply; a task
  answers iff its fresh seed reads are not all zero (an all-zero task is an infrastructure failure, as S1's PUPA).

Decision rule (S1's, held-out estimator, pooled over (task, row) of every answering task; fixed now):
- **NO ANSWER** (no out-of-sample gain) iff fewer than 4 tasks have a net gain > 0, or the pooled net gain's lower
  bound ≤ 0.
- **GENERAL** iff the held-out flaky share's lower bound > 40 % and the re-read share's lower bound > 20 %.
- **NOT GENERAL** iff the flaky share's upper bound < 40 %.
- **MIXED** otherwise.

Reported beside the verdict, not changing it (`rereadpanel.extras`, against S1's reads in `docs/round-r-data/s1`):
the in-sample gain (S1's fresh reads of the same programs) and the out-of-sample gain, the shrinkage between them with
an interval from independent row bootstraps (the winner's curse, measured); the re-read as rates out of sample
(apparent fix rate, re-read fix rate, their difference); the held-out flaky share pooled over S1's and E3's 980 rows.
Self-test: `extras` with S1's reads as both samples returns shrinkage 0, excess fix rate +0.099 [+0.060, +0.133],
ratio 0.729 and held-out flaky share 0.449 [0.13, 0.75], the numbers of the zero-cost checks and the correction.

What each verdict changes in the paper: NO ANSWER — the optimizer's in-sample gain does not survive on fresh rows; §5
reports it as selection, and the anatomy paragraph becomes conditional. GENERAL / MIXED / NOT GENERAL — §5 gets the
out-of-sample anatomy and the measured shrinkage in place of the in-sample one.

Rule power (`docs/round-r-data/e3_rule_power.py`, 100 simulations per scenario at E3's row counts, held-out
estimator; log beside it):
- A/A (the in-sample gain does not transfer): NO ANSWER 96 %, GENERAL 1 %;
- gain on never-solved rows only: NOT GENERAL 93 %, GENERAL 0 %;
- D1's size (flaky rows +0.25): GENERAL 100 %; half of it (+0.12): GENERAL 97 %;
- S1's measured size (+4 pp, about half on flaky rows): MIXED 81 %, NO ANSWER 10 %, GENERAL 9 %. At S1's size the
  anatomy verdict is expected to be MIXED; what E3 adds there is the out-of-sample gain and its shrinkage, which are
  reported whatever the verdict.

Smoke (3 tasks × 2 DEV rows, $0.07): reads, venvs and the out-of-sample path work (alignment and drift report nan, as
designed). It caught one defect: with fewer than 4 positive tasks `analyze` returned before the reported numbers,
which matter most exactly then; they are now computed whatever the verdict.

Cost: 490 rows × 10 reads = 4,900 GLM calls; S1 (6,010 reads including PUPA's failed ones) cost $4.08 → ≈ $3.5–4.5;
proxy cap $6. Workers: S1's per-task threads (6 + 5 + 4 + 2 × 5 = 25 ≤ 48).

## E4 — is the gain anatomy about GEPA or about prompt optimizers? (child of S1; `optpanel.py`; plan and fixed rule, before the run)

Question (venue review, gap 4): S1's anatomy is GEPA's. The paper may say "reflective prompt optimizers" only if
MIPROv2 and SIMBA, the two other optimizers RIDER-4D ran on the same tasks, show the same shape.

Setup:
- **Programs.** Per task the seed-0 MIPROv2 and SIMBA programs saved by RIDER-4D's competitor runs, exactly the rigid
  forms of the PeachTrees cells (`rigid_from` of ptma/ptsa, ptmb/ptsb, ptmbr/ptsbr, ptmg/ptsg, ptmc/ptsc, ptml/ptsl2,
  ptmnp/ptsnp, ptmth/ptsth): dspy program states with instructions and demos, sha256-checked on load. The node
  asserts that each loaded program differs from the seed (a demo or a new instruction).
- **Rows and reads.** S1's 490 PARETO rows of the eight tasks, in S1's task setup (S1's contracts, GLM 5.3 Flash on
  wafer/us through a new proxy /root/glitchmap13 :8805, cap $4, cache off, pass = score ≥ 1.0). Each optimizer's
  program × 2. S1's six seed reads of each row are reused (joined by uid); one fresh seed read per row measures the
  seed's drift since S1 (|z| > 3 flagged and reported; it does not change the verdict).
- **In sample, as S1.** MIPROv2 and SIMBA selected their programs on their own validation rows, which include these;
  E4 compares the shape of the gain with GEPA's in-sample S1, not its size out of sample (that is E3's question).

Decision rule (fixed now). Per optimizer, pooled over (task, row), S1's rule with the held-out estimator:
- **NO ANSWER** iff fewer than 4 tasks with net gain > 0, or the pooled net gain's lower bound ≤ 0;
- **GENERAL** iff the held-out flaky share's lower bound > 40 % and the re-read share's lower bound > 20 %;
- **NOT GENERAL** iff the flaky share's upper bound < 40 %;
- **MIXED** otherwise.

Paper level: **PROMPT-OPTIMIZERS** iff neither optimizer is NOT GENERAL and both have an answer; **GEPA-ONLY** iff
either is NOT GENERAL; **UNDETERMINED** otherwise. Reported beside: GEPA's S1 numbers under the same estimator, and
the re-read as rates per optimizer.

What it changes: PROMPT-OPTIMIZERS lets the title and §5 say "prompt optimizers"; GEPA-ONLY keeps "GEPA" and adds the
contrast; UNDETERMINED keeps "GEPA" and reports the optimizer without a gain.

Rule power (`docs/round-r-data/e4_rule_power.py`, 40 simulations per scenario and optimizer at E4's sizes, two best
reads per row; log beside it). Per optimizer: no gain (A/A) NO ANSWER 98 %; gain on never-solved rows only NOT
GENERAL 82 % (MIXED 12 %); D1's size GENERAL 100 %; half of it GENERAL 95 %; S1's measured size MIXED 75 %, NO ANSWER
25 %. Paper level: both at D1's size PROMPT-OPTIMIZERS 100 %; both at S1's size PROMPT-OPTIMIZERS 56 %, UNDETERMINED
44 %; one at D1's size and one with its gain on never rows GEPA-ONLY 82 %, PROMPT-OPTIMIZERS 12 %. PROMPT-OPTIMIZERS
built on two MIXED verdicts means "not inconsistent with GEPA's shape", and is worded so.

Smoke (3 tasks × 2 rows, $0.06): the saved programs load with their demos (AIME MIPROv2 4, SIMBA 1; LCB 4 / 2; BFCL 0 /
0 with new instructions of 2,321 / 1,671 characters against the seed's 472), no program carries its own LM (every call
went through the proxy), S1's seed reads join by uid, and the analysis runs to its verdict. The node now also asserts
that a loaded program differs from the seed.

Cost: 490 rows × 5 reads = 2,450 GLM calls; MIPROv2's and SIMBA's demos lengthen the prompts → ≈ $1.5–3; proxy cap
$4. Workers: 5 + 4 + 3 + 2 × 5 = 22, with E3's 25 running: 47 ≤ 48.

## E2 — does the referee result hold for a second task-model family? (child of R1; `judgestrength.py` with `"harvest": true`; plan and fixed rule, before the run)

Question (venue review, gap 2): R1's null (no code of a Luna-built, agreement-accepted AdaMAST taxonomy passes the
referee) was measured on traces of one task model, GLM 5.3 Flash. E2 repeats arm A2 on traces of another family.

Setup:
- **Traces.** Fresh base-program rollouts with `deepseek/deepseek-v4-flash-0731` on N1's taxonomy rows (PARETO[100:300],
  200 per task) of HotpotQA, HoVer and IFBench, made inside the node exactly as `xm.py harvest` made N1's GLM traces
  (same contracts, programs, metrics, BM25 service, client sampling settings). The proxy (/root/glitchmap14, :8806,
  cap $4) serves the task model as TASK_MODEL, pinned to nebius/fp8 ($0.14 / $0.28 per Mtok, under the $1 cap; the
  0731 endpoint the sister project once used, novita, now quotes $1.23 and is not used).
- **Taxonomy and judge.** Arm A2 only: a stock AdaMAST taxonomy generated by GPT-6 Luna on the 200 new traces of each
  task (`adamast_gen.py`, as R1 generated ToolHop's and BFCL's), and the Luna judge, score-blind, two reads; effort
  medium, as R1. The referee with R2's settings (pass-fire ≤ 5 %, κ lower bound ≥ 0.6, ≥ 8 fires).

Decision rule (R1's, on three tasks; fixed now):
- **JUDGE-DEPENDENT** iff pooled pass-fire < 15 %, or a code is certified on ≥ 2 of the 3 tasks;
- **JUDGE-INDEPENDENT** iff pooled pass-fire ≥ 15 % with bootstrap lower bound ≥ 10 %, the any-code AUC < 0.70 on
  ≥ 2 of 3 tasks (R1: ≥ 3 of 5), and at most one task with a certified code;
- **MIXED** otherwise, per task.

What it changes: JUDGE-INDEPENDENT — R1's null holds on a second task-model family; the paper drops "one task model"
from the referee half's limits. JUDGE-DEPENDENT — on deepseek's traces the taxonomy passes; the null is specific to
GLM's traces and the paper says so. MIXED — per-task wording.

Rule power (`docs/round-r-data/e2_rule_power.py`, 300 simulations per scenario; GLM-like and weaker pass counts; log
beside it): a judge that validates the taxonomy (pass-fire 8 %, real codes on 2 tasks) → JUDGE-DEPENDENT 100 %;
agreement without validity (pass-fire 25 %, AUC 0.60) → JUDGE-INDEPENDENT 99–100 %; R1's own A2 numbers → JUDGE-
INDEPENDENT 99 %; borderline (pass-fire 15 %, one real code, AUC 0.68) → split about 50 / 40 / 10.

Smoke (3 tasks × 8 rows, $0.19, 25 min): deepseek served by Nebius on every harvest call, Luna (OpenAI) on every
judge and generation call; BM25 healthy; a HotpotQA taxonomy generated on 8 traces (455 generation calls, about 20
minutes: generation, not the judge, sets the wall clock); HoVer and IFBench judged with R1's Luna taxonomies; the
analysis ran to a verdict. No defect found.

Cost: harvest 600 deepseek rollouts ≈ $0.2; three Luna generations ≈ $0.6–1; 1,200 Luna judge calls ≈ $1.2–1.6 →
≈ $2–3; proxy cap $4. Workers: 3 × 8 harvest threads, then 3 × 8 judge threads = 24; launched after E3 ends (E4's
22 running: 46 ≤ 48).

## E3 — result (run dd361c22, node ab21d9dd, 83 min, $4.27): **MIXED**

From the run's result block (held-out estimator). Pooled over the 8 tasks' 490 DEV rows, which no GEPA run selected on:

- **Out-of-sample net gain +4.8 pp [+2.7, +7.0]**, all 8 tasks positive (NatPlan +9.8, ToolHop +9.7, AIME +7.4,
  GPQA +5.2, BFCL +4.3, BIRD +4.2, LiveBench +2.7, LCB +0.9). In-sample on S1's fresh reads of the same programs:
  +4.3 pp [+2.2, +6.5]. **Shrinkage −0.5 pp [−3.6, +2.5]**: none between selection rows and fresh rows.
- Held-out flaky share **55.7 % [29.0, 80.1]** on DEV (S1 in sample: 44.9 % [10.7, 73.5]); pooled over S1 and E3's
  980 rows **50.6 % [31.0, 68.7]**. Re-read share 0.77 [0.69, 0.86]; as rates, the best program fixes 0.340 of seed
  failures, another seed read 0.262: **excess +0.078 [+0.045, +0.112]**.
- Rule: gain lower bound > 0 with 8 positive tasks; flaky lower bound 29 % ≤ 40 %, upper 80 % ≥ 40 % → **MIXED**, as
  the simulation expected at S1's size (81 %).

The winner's curse, measured (`docs/round-r-data/e3_shrinkage.py`, $0, log beside it): GEPA's own saved in-sample
numbers (best candidate's PARETO mean − saved seed) give **+12.8 pp**; fresh reads of the same programs on the same
rows +4.3; fresh rows +4.8. The shrinkage sits in the selection-time scores (one read per candidate, the maximum of
many), not in the rows: the gain the program really has transfers to rows it never saw. Caveat: the saved scores were
served by open-inference fp4 / coreweave fp8 and the fresh ones by wafer, and BFCL's and ToolHop's seeds drifted
(S1), so part of the +12.8 → +4.3 step is serving, not selection.

What it says for the paper: the optimizer's real gain is about 4–5 pp and survives out of sample; about half of it
(50 % [31, 69] pooled) sits on rows the seed solves only sometimes, and a re-read of the seed alone produces about
three quarters of the apparent fixes. The headline "the optimizer reports +13 pp, a fresh read finds +4–5" is a
measured winner's curse of the selection score.

## E4 — result (run d362aa15, node a95fef4f, 63 min, $2.46): **PROMPT-OPTIMIZERS**

From the run's result block. S1's 490 PARETO rows, S1's six seed reads, each optimizer's saved program × 2,
held-out estimator:

| optimizer | tasks positive | net gain | flaky share (held out) | re-read share | rates: best / re-read / excess | verdict |
|---|---|---|---|---|---|---|
| GEPA (S1, two programs × 2) | 7 / 8 | +4.3 pp [+2.3, +6.5] | 44.9 % [10.7, 73.5] | 0.73 [0.65, 0.82] | 0.364 / 0.265 / +0.099 | MIXED |
| MIPROv2 | 6 / 8 | +3.5 pp [+1.0, +6.1] | 68.8 % [24.4, 132] | 0.77 [0.68, 0.87] | 0.345 / 0.265 / +0.080 | MIXED |
| SIMBA | 7 / 8 | +5.6 pp [+2.9, +8.3] | 65.9 % [40.06, 93.4] | 0.73 [0.64, 0.83] | 0.365 / 0.265 / +0.100 | GENERAL |

Neither optimizer is NOT GENERAL and both answer → **PROMPT-OPTIMIZERS**. SIMBA's flaky lower bound clears 40 % by
0.06 pp; the claim is "all three optimizers have the same shape", not "SIMBA is more stabilizing".

Per task: the gains concentrate where GEPA's do (AIME +15.6 / +22.2, ToolHop +12.3 / +18.3, BIRD +11.0 / +5.0); on
ToolHop, as for GEPA, the gain sits on never-solved rows (re-read share 0.33 / 0.22); MIPROv2 loses on BFCL (−9.2 pp
[−18.4, −0.3]). BFCL's fresh seed read drifted +14 pp since S1 (z +4.0, flagged; reported, the verdict uses S1's
reads for both, so a drift in the seed alone would bias BFCL's gain down for both optimizers).

What it says for the paper: the anatomy is not GEPA-specific. Three reflective prompt optimizers with different search
procedures (GEPA's reflective mutation, MIPROv2's Bayesian instruction/demo search, SIMBA's stochastic introspection)
gain 3.5–5.6 pp on these tasks, and for each a re-read of the seed produces about three quarters of the apparent
fixes; the title may say "prompt optimizers".

## E2 — result (run fd7e2e90, node 77f75b79, 40 min, $2.17): **JUDGE-INDEPENDENT**

From the run's result block. Fresh `deepseek-v4-flash-0731` rollouts (Nebius fp8) on N1's 200 rows per task: pass rate
HotpotQA 0.605, HoVer 0.370, IFBench 0.620 (GLM's N1 traces: 0.560 / 0.475 / 0.780). Luna-built AdaMAST taxonomies
(26 / 19 / 27 codes; HotpotQA's `review_required`, used as returned, as in R1), Luna judge, two reads.

| task (fail / pass) | fires on passes | on failures | any-code AUC | certified | best near-miss |
|---|---|---|---|---|---|
| HotpotQA (79 / 121) | 44 % | 57 % | 0.57 | none | A.2 6/0, lift +0.08 [0.02, 0.14], κ LB 0.24 |
| HoVer (125 / 74) | 73 % | 88 % | 0.58 | none | C.4 13/1, lift +0.09, κ LB 0.33; C.7 lift +0.18, pass-fire 17.6 % |
| IFBench (75 / 123) | 50 % | 92 % | 0.71 | none | B.2 54/22, lift +0.54 [0.42, 0.66], pass-fire 17.9 % |
| **pooled** | **52.8 % [LB 47.5]** | | | **0 of 3** | |

Rule: pooled pass-fire 52.8 % ≥ 15 % with lower bound 47.5 % ≥ 10 %; AUC < 0.70 on 2 of 3 (HotpotQA, HoVer); no task
with a certified code → **JUDGE-INDEPENDENT**.

What it says: R1's null is not a property of GLM's traces. On a second task-model family the agreement-accepted Luna
taxonomy still fires on about half of the passing runs, and no code passes the referee. IFBench is again the task
where codes track outcomes best (AUC 0.71, as R1's 0.77), with B.2 a real-looking signal that fails only on
pass-fire (17.9 % > 5 %). The paper drops "one task model" from the referee half's limits; it still has one judge
family (Luna), and R6's frontier judge on one task.

## Round E — outcome (2026-12-06; $10.0 of the ~$15 the venue review asked for)

E1 MIXED ($0.97), E3 MIXED ($4.27), E4 PROMPT-OPTIMIZERS ($2.46), E2 JUDGE-INDEPENDENT ($2.17); smokes $0.33.
Paper consequences, to be written in the rewrite: (1) the referee's null holds on two task-model families and is
bounded by how legible the outcome is from a score-blind trace (E1); (2) a prompt optimizer's real gain (4–5 pp)
survives out of sample, its selection-time score (+12.8 pp) does not, and about half of the real gain sits on rows the
seed solves sometimes, with a re-read producing about three quarters of the apparent fixes, for GEPA, MIPROv2 and
SIMBA alike.

## E5 — is it AdaMAST only? MAST's 14 modes, score-blind (child of R1; `judgestrength.py` with `"a1_judge": "glm"`; plan and fixed rule, before the run)

Question (venue review, E5): R1's null (no code certified, codes fire on passing runs) was measured on AdaMAST
taxonomies, which are built from the traces and accepted on annotator agreement. Does it hold for a fixed, published,
hand-made taxonomy? R2 judged MAST only score-aware (arm c: certified FM-1.1 and FM-3.3 on IFBench); here the judge
does not see the score, as in N1 and R1.

Setup:
- **Traces.** R1's: N1's 200 base-program rollouts on HotpotQA, HoVer, IFBench; N3's 150 / 147 on ToolHop / BFCL. No
  task-model call; outcomes as saved.
- **Taxonomy.** MAST's 14 failure modes (Cemri et al., arXiv 2503.13657; `experiments/screens/data/mast_taxonomy.json`,
  the paraphrase R2 used), for both arms.
- **A1 (reported).** GLM 5.3 Flash judge (wafer/us), stock `LLMFailureJudge`, score-blind, two reads. With R2's arm c
  it isolates what the score adds: same taxonomy, same judge, score-aware vs score-blind.
- **A2 (in the rule).** GPT-6 Luna judge, effort medium, the same, two reads. The judge of R1's A2 and E2.
- **Referee.** R2's settings (pass-fire ≤ 5 %, κ lower bound ≥ 0.6, ≥ 8 fires).

Decision rule = R1's, on A2, five tasks (fixed now):
- **MAST-VALID** (R1's JUDGE-DEPENDENT) iff pooled pass-fire < 15 %, or a code is certified on ≥ 2 of the 5 tasks;
- **NOT ADAMAST-ONLY** (R1's JUDGE-INDEPENDENT) iff pooled pass-fire ≥ 15 % with lower bound ≥ 10 %, any-code AUC < 0.70
  on ≥ 3 of 5 tasks, and at most one task with a certified code;
- **MIXED** otherwise, per task.

What it changes: NOT ADAMAST-ONLY — the referee null holds for a fixed expert taxonomy too; the paper's claim is about
score-blind trace coding, not about AdaMAST's induction. MAST-VALID — a hand-made taxonomy passes where an
agreement-induced one does not; the paper's claim narrows to induced taxonomies and says so. MIXED — per task.

Rule power: the traces and passing counts are R1's, so R1's simulation applies unchanged
(`docs/round-r-data/e5_rule_power.log`, 300 simulations): a judge whose codes track outcomes (pass-fire 8 %, real codes
on 3 tasks) → MAST-VALID 100 %; agreement without validity (pass-fire 25 %, AUC 0.60) → NOT ADAMAST-ONLY 98 %;
borderline (pass-fire 15 %, one real code, like R2's score-aware MAST) → split 53 / 38 / 9.

Cost: 2 × 1,042 Luna calls ≈ $2–2.5; 2,084 GLM calls ≈ $0.3; proxy cap $5. Workers 5 × 4 = 20.

## E7 — N3 at adequate n (R5 of the second review; child of N3; `fatetools.py` with `"rule": {"kind": "r5"}`; plan and fixed rule, before the run)

Question (docs/GLITCHMAP-NEXT-FABLE-20261205.md R5; venue review E7): N3 found the row's history predicts which failures
an optimizer fixes (AUC 0.84) and AdaMAST's codes do not (0.49), but on 46 rows; on matched rows without the dead tier
the history AUC was 0.66 [0.45, 0.84]. Does the comparison hold at about 100 rows?

Setup (all stock, GLM 5.3 Flash on wafer/us for every role, as N3):
- **New tasks.** BIRD (50 PARETO rows, 2 saved GLM GEPA runs), LCB (80, 3), GPQA (45, 2), NatPlan (50, 2); S1's
  contracts and venvs. Base program × 3 reads per row (675 rollouts), stock AdaMAST generation on them, stock judge ×2.
- **Reused.** ToolHop and BFCL: N3's saved judgments (`docs/round-n-data/n3`), same protocol, no call.
- **Fate.** As N3: unit = (row, saved run) where the run's seed fails the row; outcome = the run's best program solves
  it; history = solve rate over the other runs' candidates; AdaMAST = −(mean distinct codes over the row's rollouts).
- **Primary set (fixed in R5).** Matched rows: the fresh base fails the row at least twice in three reads.
- Alignment check as N3 (per-row correlation of fresh base rate and saved seed ≥ 0.3, else the task drops).

Decision rule (R5, fixed), pooled over aligned tasks, bootstrap over (task, row), 2,000 draws:
- **HOLDS AT N** iff AUC(history) − AUC(AdaMAST) on matched rows has a lower bound > 0, and AUC(history) on matched rows
  outside the dead tier (history rate > 5 %) has a lower bound > 0.5;
- **DOES NOT HOLD** otherwise, with the failing clause named. NO ANSWER if fewer than 10 matched rows or 5 non-dead.

Known before the run (`docs/round-r-data/e7_history_replay.py`, log beside it; $0): the history half is a replay of
saved data. With S1's six fresh seed reads standing in for the matched filter, the six tasks give 209 matched pairs on
100 rows (55 non-dead); AUC(history) 0.844 [0.771, 0.904], without the dead tier 0.670 [0.549, 0.779], so the second
clause is expected to pass. Recomputed on N3's two tasks alone the code reproduces the correction above (0.903 vs
0.460; no-dead 0.72 [0.48, 0.90]: DOES NOT HOLD at n = 28 rows, which is why E7 exists).
Rule power (100 simulations on those clusters, AdaMAST's per-row score simulated): AdaMAST unrelated to the outcome
→ HOLDS AT N 100 %; a weak real AdaMAST signal (AUC ≈ 0.60) → 77 %; AdaMAST as informative as the history → 0 %.

What it changes: HOLDS AT N — §2's "the row's history, not the codes, predicts what an optimizer fixes" stands at
adequate n on six tasks, including non-QA ones. DOES NOT HOLD — the claim is cut back to the tasks where it holds, or
to the dead-vs-live split only.

Cost: 675 GLM rollouts + 4 GLM AdaMAST generations + 1,350 GLM judge calls ≈ $2–3; proxy cap $5. Workers 4 × 6 = 24
(E5 running with 20: 44 ≤ 48).

## E5 — result (run a946afaf, node b116f39f, 20 min, $2.02): **NOT ADAMAST-ONLY** (R1's JUDGE-INDEPENDENT)

From the run's result block. MAST's 14 modes as the taxonomy of both arms, score-blind, two reads. Pass-fire = passing
traces with any code (read 1); AUC = any-code failure AUC. No code was certified on any task in either arm.

| task (fail / pass) | A1 GLM judge: pass-fire, AUC | A2 Luna judge: pass-fire, AUC | best A2 near-miss |
|---|---|---|---|
| HotpotQA (88 / 112) | 42 %, 0.57 | 26 %, 0.60 | FM-3.3 16/1, lift +0.17 [0.09, …], pass-fire 0.9 %, κ LB 0.40 (fails (iii)) |
| HoVer (105 / 94) | 85 %, 0.54 | 91 %, 0.49 | FM-3.2 29/6, lift +0.21 [0.11, …], pass-fire 6.4 %, κ LB 0.40 |
| IFBench (44 / 156) | 37 %, 0.66 | 30 %, 0.71 | FM-1.1 32/29, lift +0.54 [0.39, …], pass-fire 18.6 %, κ LB 0.66 |
| ToolHop (63 / 86) | 86 %, 0.48 | 44 %, 0.63 | FM-1.3 23/15, lift +0.19, pass-fire 17.4 % |
| BFCL (31 / 113) | 91 %, 0.53 | 52 %, 0.61 | FM-1.3 14/28, lift +0.20, pass-fire 24.8 % |
| **pooled pass-fire** | 64.3 % [LB 61.1] | **46.2 % [LB 42.6]** | |

Rule on A2: pooled pass-fire 46.2 % ≥ 15 % with lower bound 42.6 % ≥ 10 %; AUC < 0.70 on 4 of 5 (all but IFBench, 0.71);
no task with a certified code → **NOT ADAMAST-ONLY**. A1 (GLM) meets the same rule (pass-fire 64 %, AUC < 0.70 on 5 of 5).

What it says:
- The null is not a property of AdaMAST's induction. A fixed, published, hand-made taxonomy applied score-blind fires
  on 26–91 % of passing runs (Luna) and certifies nothing, like the induced ones (R1 A2: pooled 43.8 %).
- **What the score adds.** R2's arm c judged the same MAST list with the same GLM judge but saw the metric's verdict, and
  certified FM-1.1 and FM-3.3 on IFBench. Score-blind (A1) the same codes fire on 20 % of IFBench's passes (FM-1.1 22/31,
  FM-3.3 16/32): the certification came from the score in the prompt, not from the trace. This is the cleanest
  instance of the paper's point that a trace-only code is only as good as the outcome is legible from the trace (E1).
- Near-misses again cluster where the outcome is legible (IFBench, AUC 0.71) and on a few rare codes that fail only
  on test–retest κ (HotpotQA FM-3.3, HoVer FM-3.2 at κ LB 0.40).
- A Luna judge fires less than GLM on tool traces (ToolHop 86 → 44 %, BFCL 91 → 52 %), as in R1.

Data: `docs/round-r-data/e5/<task>/{result.json,judgments.jsonl}`, `run-e5.log`.

## E7 — result (run 38656dcd, node 19f9b132, 111 min, $1.22): **HOLDS AT N**

From the run's result block. New tasks: base program × 3 reads on every PARETO row, stock GLM AdaMAST taxonomy and judge
× 2; ToolHop / BFCL from N3's judgments.

| task | rollouts, pass rate | AdaMAST taxonomy (gate) | fires on passes / fails | alignment | fate pairs | AUC history / AdaMAST (all pairs) |
|---|---|---|---|---|---|---|
| BIRD | 149, 0.39 | accepted, 22 codes (κ 1.00) | 81 % / 90 % | 0.77 | 68 | 0.851 / 0.568 |
| LCB | 232, 0.53 | review_required, 19 (κ 0.19) | 23 % / 85 % | 0.77 | 102 | 0.785 / 0.637 |
| GPQA | 134, 0.64 | accepted, 17 (κ 1.00) | 17 % / 60 % | 0.76 | 33 | 0.831 / 0.665 |
| NatPlan | 149, 0.86 | review_required, 15 (κ 0.73) | 93 % / 86 % | **0.22: no answer** | 12 | 0.852 / 0.426 |
| ToolHop (N3) | 149, 0.58 | accepted, 16 | 99 % / 97 % | 0.63 | 68 | 0.800 / 0.546 |
| BFCL (N3) | 142, 0.78 | accepted, 32 | 86 % / 84 % | 0.74 | 21 | 0.966 / 0.322 |

Primary set, pooled over the five aligned tasks (matched rows: the fresh base fails ≥ 2 of 3): 225 pairs on **104
rows** (60 outside the dead tier; BIRD 30, LCB 33, GPQA 13, ToolHop 20, BFCL 8):
- AUC(history) **0.829 [0.751, 0.891]**; AUC(AdaMAST) **0.481 [0.382, 0.595]**;
- difference **+0.348 [+0.217, +0.466]** → first clause passes;
- AUC(history) without the dead tier **0.693 [0.583, 0.792]** → second clause passes (lower bound > 0.5).

**HOLDS AT N.** N3's comparison holds at about twice N3's rows and on three more task types (SQL, code, science QA): the
row's history predicts which failures a GEPA run fixes, also among rows that are not dead; the AdaMAST codes do not
(AUC at chance). NatPlan drops out by the alignment check (its fresh base pass rate 0.86 vs saved order, corr 0.22),
as in S1, where its alignment was 0.33.

What else it shows:
- **Where codes are selective, they separate passes from failures but still do not predict fixes.** On LCB and GPQA the
  stock taxonomy fires on 17–23 % of passes and 60–85 % of failures, the most selective AdaMAST ever measured here,
  yet AUC(AdaMAST) for fixability is 0.64–0.67 against the history's 0.79–0.83. Telling a failure apart is not the
  same as telling which failure an optimizer will fix.
- AdaMAST's own gate accepted the taxonomies that fire on 81 % of BIRD's passes (κ 1.00) and flagged LCB's, which is
  the selective one (κ 0.19): the gate again measures agreement, not validity (N3, R1).
- Cost $1.22 (smoke $0.21), under the $2–3 estimate.

Data: `docs/round-r-data/e7/<task>/{result.json,judgments.jsonl,adamast/{taxonomy,manifest}.json}`, `run-e7.log`.

## Round E, second part — outcome (2026-12-07; $3.4 with smokes)

E5 NOT ADAMAST-ONLY ($2.02): a fixed hand-made taxonomy (MAST) applied score-blind certifies nothing either, and R2's
score-aware certification of MAST codes came from the score. E7 HOLDS AT N ($1.22): the row's history beats AdaMAST's
codes at predicting which failures an optimizer fixes on 104 matched rows of five tasks, also outside the dead tier.
E6 kit ready (`docs/e6-human-check`, 80 blinded pairs; human labels pending). E8 (TRAIL) needs Hugging Face access the
owner has to accept. Archived to R2: `index/2026-12-07-e57.json`. Proxies 15 and 16 stopped.

## E8 — the referee on human failure labels (TRAIL's GAIA split; `docs/round-r-data/e8_trail.py`; $0; plan and fixed rule, before the outcomes)

Question (venue review, E8): every code the referee has judged so far came from an LLM judge. Do **human** expert failure
labels behave differently: do they track outcomes, or do experts too mark "errors" on runs that succeed?

Data (gated; not copied into this public repository, only aggregates are): TRAIL (Deshpande et al., arXiv 2505.08638;
Hugging Face PatronusAI/TRAIL, MIT plus the card's terms: evaluation only, no redistribution), GAIA split: 117 smolagents
traces with human-annotated errors (category, evidence, impact). TRAIL has no outcome. It is recovered by matching each
trace to its GAIA validation question (gated gaia-benchmark/GAIA, `2023/validation/metadata.parquet`; 99 of 117 match
one question, the rest are dropped) and scoring the final answer (output of the top-level `CodeAgent.run` span) with
GAIA's published `question_scorer`.

Codes: per trace the set of TRAIL categories annotated on it (primary); HIGH-impact categories only (reported).
Referee: R2's settings, but TRAIL has one annotation per trace, so test–retest (iii) is not testable and is waived; a
category is certified on (i) lift lower bound > 0, (ii) pass-fire ≤ 5 %, and ≥ 8 fires.

Decision rule (fixed now, before any outcome is computed):
- **HUMAN-DIAGNOSTIC** iff at least one category is certified;
- **HUMAN-DESCRIPTIVE** iff none is, and the any-category pass-fire is ≥ 15 % with bootstrap lower bound ≥ 10 %;
- **MIXED** otherwise; NO ANSWER if fewer than 15 passing or 15 failing matched traces.

What it changes: HUMAN-DESCRIPTIVE — experts, too, mark errors on successful runs and no category separates outcomes:
"failure codes describe behaviour, not failure" is not an artefact of LLM judges, and E6's human check has an external
counterpart. HUMAN-DIAGNOSTIC — human labels can track outcomes where score-blind LLM codes do not; the paper's claim is
about LLM-applied taxonomies and says so. MIXED — reported as is.

Rule power (`e8_rule_power.log`, 100 simulations at 99 traces and pass rates 0.25 / 0.40 / 0.55, eight categories):
one real detector among descriptive categories → HUMAN-DIAGNOSTIC 95–100 %; all categories descriptive (pass-fire
0.20, fail-fire 0.35) → HUMAN-DESCRIPTIVE 86–99 % (falsely DIAGNOSTIC 1–14 %, highest at 25 passes); experts marking
almost nothing → MIXED 100 %.

## E8 — result ($0; `e8_result.json`, aggregates only): **HUMAN-DIAGNOSTIC** by the rule, on thin ground

Recovered outcomes: 103 of 117 TRAIL GAIA traces match one GAIA validation question (13 match none, 1 is ambiguous; one
annotation file needed its trailing commas removed). GAIA's scorer passes **17 (16.5 %)** and fails 86.

| codes | pass-fire any (LB) | fail-fire any | certified | mean errors pass / fail |
|---|---|---|---|---|
| all categories | **94.1 % (82.4)** | 98.8 % | Tool Output Misinterpretation (12 / 0, lift +0.14 [+0.07, +0.22]) | 4.4 / 5.3 (AUC of the count 0.63) |
| HIGH impact only | **76.5 % (58.8)** | 84.9 % | none → HUMAN-DESCRIPTIVE | |

By the fixed rule the primary verdict is **HUMAN-DIAGNOSTIC**: one human category passes (i) and (ii) with 12 fires.

Read with this, computed **after** the run (`e8_power_after.log`, 200 simulations at the realised 17 / 86 and 23
categories): the pre-run power covered ≥ 25 passing traces. At 17, a category with no fire on a pass needs only 0 of 17,
and a purely descriptive set of 23 categories is called DIAGNOSTIC 36 % of the time (a real detector: 81 %). So the one
certification is weak evidence; with 17 passes a pass-fire of 0 has a 95 % upper bound near 18 %.

What holds regardless of that:
- **Human experts mark errors on 94 % of successful runs**, and on 76 % with an error they rated HIGH impact. Goal
  Deviation, Instruction Non-compliance, Task Orchestration and Language-only each appear on 35–47 % of the passing runs.
  Lifts of the frequent categories run from −0.18 to +0.18, none with a lower bound above 0.
- So the pattern of R1, E2 and E5 is not an LLM-judge artefact: under TRAIL's taxonomy, human annotators also describe
  behaviour that successful runs share. The number of errors only weakly tracks failure (AUC 0.63).
- The single candidate (Tool Output Misinterpretation) is a natural one, a failure to read a tool's result, and is the
  sort of code E6's human check and a larger corpus can confirm.

Limits: GAIA only (SWE-bench traces have no recoverable outcome without running their tests); 17 passing traces; outcomes
from GAIA's scorer on the recorded final answer; TRAIL's category names are used as given (some near-duplicates, e.g.
"Goal Deviation" / "Goal deviation"). Data stay in `C:\projects\glitchmap-private\e8` (not in this public repository).

## E8b — plan (fixed before any outcome was computed): a second public corpus, MAST's own labels

Why: E8 has 17 passing traces, too few to trust its one certification (36 % false DIAGNOSTIC at that size). A second
corpus with recoverable outcomes and far more passes tests the same claim on the same 14 modes E5 used.

Data: MAST-Data (Cemri et al., arXiv 2503.13657; `mcemri/MAD`), Magentic-One (GPT-4o) on GAIA: 195 traces, each
labelled on the 14 MAST modes by the authors' LLM annotator (validated by them against human annotators; their 19-trace
human-labelled set is too small to use alone). Before outcomes: 170 traces match exactly one GAIA validation question
(143 distinct tasks, 27 repeated), 178 of 195 carry a `FINAL ANSWER:` line, and no trace contains the gold answer
(checked for ground-truth / expected-answer / is-correct markers: only file listings and web text). The annotator
marks at least one mode on 153 of 195 traces. AG2's GSM / MMLU / Olympiad traces are excluded: only 30 of 597 carry an
outcome field, and its meaning is unclear. Code / SWE traces have no recoverable outcome without running them.

Outcome: GAIA's scorer on the last `FINAL ANSWER:` line; a matched trace without one is scored as no answer (fail).

Rule (`docs/round-r-data/e8b_mast.py`; E8's verdict function unchanged, modes as codes, retest waived):
MAST-DIAGNOSTIC if a mode is certified (lift LB > 0, pass-fire ≤ 5 %, ≥ 8 fires); MAST-DESCRIPTIVE if none is and
any-mode pass-fire ≥ 15 % with LB ≥ 10 %; MIXED otherwise; NO ANSWER below 15 passes or 15 failures. Reported beside it:
per-mode pass-fire and lift, AUC of the number of modes, and the verdict on the first trace per task (sensitivity to
repeats).

Rule power (`e8b_rule_power.log`, 100 simulations at 170 traces, pass rates 0.25 / 0.35 / 0.45, 14 modes): one real
detector among descriptive modes → DIAGNOSTIC 87–95 %; all descriptive (pass-fire 0.30, fail-fire 0.40) → DESCRIPTIVE
100 % (false DIAGNOSTIC 0 %); annotator marking almost nothing → MIXED 93–99 %.

What it changes: MAST-DESCRIPTIVE — the MAST authors' own annotations, on their own corpus, mark failure modes on
successful runs and no mode separates outcomes; E5's score-blind result is not a property of our judge. MAST-DIAGNOSTIC —
at least one MAST mode, as its authors apply it, tracks GAIA failure; the paper names it and narrows its claim.

## E8b — result ($0; `e8b_result.json`, aggregates only): **MAST-DIAGNOSTIC** by the rule, fragile; the modes do track failure here

Recovered outcomes: 177 of 195 Magentic-One traces match one GAIA validation question (18 match none); 15 of the 177
have no `FINAL ANSWER:` line and are scored as failures. GAIA's scorer passes **50 (28.2 %)** and fails 127.

| | pass-fire any (LB) | fail-fire any | certified | AUC of the number of modes |
|---|---|---|---|---|
| all 177 (primary) | **50.0 % (38.0)** | 90.6 % | FM-1.4 (14 / 1, lift +0.09 [+0.02, +0.16]) → **MAST-DIAGNOSTIC** | **0.81** |
| first trace per task (149) | 52.4 % (35.7) | 89.7 % | none → MAST-DESCRIPTIVE | |
| post-hoc: with a final answer only (156) | 50.0 % (35.4) | 88.9 % | FM-1.4 | 0.80 (trace length alone: 0.73) |

Per mode (pass-fire / lift [95 % CI]): every one of the 14 has a positive lift, 12 with a lower bound above 0. The
largest: FM-3.3 Incorrect Verification 22 % / +0.48 [+0.33, +0.63]; FM-3.1 Premature Termination 8 % / +0.42;
FM-2.2 Fail to Ask for Clarification 10 % / +0.41; FM-2.6 Reasoning-Action Mismatch 20 % / +0.41; FM-1.5 Unaware of
Termination Conditions 6 % / +0.33; FM-1.3 Step Repetition 32 % / +0.31. Only FM-1.4 (Loss of Conversation History)
reaches pass-fire ≤ 5 % with ≥ 8 fires, and it loses certification when repeated tasks are dropped. The post-hoc row
(written after the result, `e8b_posthoc.log`) also drops 6 traces whose text matches two GAIA questions with the same
answer.

Annotator and outcome: the MAST annotator is o1, prompted with the trace, the MAST definitions and few-shot examples
(Cemri et al., §3, read with `orx paper 2503.13657`); no outcome is given, and no trace contains the gold answer (plan).
But on GAIA a failing Magentic-One run usually *shows* its failure: it stalls, repeats, gives up or answers without
verifying — trace length alone separates outcomes with AUC 0.73. The paper's own Appendix J.1 reports the same pattern
(FM-1.5 and FM-2.4 almost only in failures, FM-3.2 / FM-3.3 also in successes); E8b reproduces it independently.

What it changes:
- **The claim narrows, and becomes sharper.** MAST modes, applied by their authors to long-horizon agent traces where
  failure is a visible process breakdown, do track failure (AUC 0.81). Applied score-blind to our five short tasks where
  failure is a wrong answer behind an ordinary-looking process (E5), they do not (AUC < 0.70 on 4 of 5). Whether a
  failure taxonomy is diagnostic depends on whether failure leaves a process trace, not on the taxonomy.
- **What holds on every corpus:** a fired code is not evidence of failure. Successful runs carry at least one code on
  46 % (E5, our tasks, score-blind Luna), 50 % (E8b, MAST's own annotator), 94 % (E8, TRAIL's human experts).
- **Strict certification stays rare:** 1 of 14 MAST modes at 177 traces, and not robust to repeated tasks; 1 of 23
  TRAIL categories at 17 passes. A code that is both selective and frequent enough to act on alone is the exception.

## E6 — result ($0; `docs/round-r-data/e6_analyze.py`, `e6_result.log`; labels `docs/e6-human-check/labels-human.xlsx`): **BOTH**

One human labeller (confirmed by the owner, 2026-12-07; all 80 rows labelled with evidence,
MINUTES left empty), blind to outcomes and to which rows are controls. Planned reading from the kit's README (committed
with the kit, before any label). Share "present" = present / all rows; "unclear" counts as not present (2 rows; the rule
for them was written after the overall counts were seen, and dropping them changes 61.7 → 63.8 %).

| rows | present | absent | unclear | present share [95 % CI] |
|---|---|---|---|---|
| primary: code fired on a passing run (60) | 37 | 21 | 2 | **61.7 % [50.0, 73.3]** |
| control: code fired on a failing run (20) | 18 | 2 | 0 | 90.0 % [75.0, 100.0] |

Control minus primary: +28.3 pp [+10.0, +45.0]. Planned reading: 30 % < 61.7 % < 70 % → **BOTH**.

Primary rows by task: HotpotQA 10/12, ToolHop 10/12, HoVer 7/12, IFBench 7/12, **BFCL 3/12**. By code family: A 13/18,
B 1/5, C 23/37. By the judge's own stability: codes that also fired on read 2, 27/39 (69 %); codes that did not, 10/21
(48 %).

What it says:
- **Most codes on passing runs name behaviour that is really there** (about 6 in 10): the run made an unsupported
  inference or skipped a check and still got full credit. That is the paper's "codes describe behaviour, not failure",
  now confirmed by a human reading the traces, not by the judge.
- **A sizeable minority is the judge's invention** (about 4 in 10 on passes, 1 in 10 on failures): the judge is
  markedly more accurate on failing runs (+28 pp), so a code on a passing run is less trustworthy than the same code on
  a failing one. BFCL's codes on passes are mostly not there (3/12), as are family B's (1/5).
- Read with R1 A2's pooled pass-fire of 43.8 %: real coded behaviour on roughly a quarter of passing runs, judge error
  on most of the rest. Both halves of the claim stand: codes fire on successes because successes contain the coded
  behaviour, and because the judge over-fires.
- Limits: one labeller, so no inter-labeller κ; 60 primary rows (interval ± 12 pp); one judge (Luna) and one taxonomy
  family (Luna-built AdaMAST).

## E8c — plan (2026-12-14; rule fixed and simulated before any outcome is computed, $0, no model call)

Question: E8b's MAST-DIAGNOSTIC rests on one mode, 1.4 "loss of conversation history" (14 fail / 1 pass fire), and
is lost on the first trace per GAIA task. Does any MAST mode, 1.4 in particular, certify on another system, model and
benchmark labelled by the same o1 annotator?

Corpus: MAST-Data AG2 / Olympiad / GPT-4o, 206 traces (left out of D6 because its answers are expressions). Outcomes
recovered against OlympiadBench (`Hothan/OlympiadBench`, OE_TO_maths_en_COMP, 675 problems with `final_answer`):
problem matched on its first 60 alphanumeric characters; last non-empty `\boxed{}` scored with `math-verify`; no boxed
answer = fail; unmatched, ambiguous or unparsable gold = excluded and counted. Data stays in
`C:\projects\glitchmap-private\e8\`; only aggregates enter git. Script: `docs/round-r-data/e8c_olympiad.py`.

Rule: E8b's verdict function unchanged (MAST-DIAGNOSTIC / MAST-DESCRIPTIVE / MIXED; NO ANSWER below 15 of either).
1.4 REPLICATES if certified here; NOT REPLICATED if ≥ 8 fires and not certified; UNTESTABLE below 8 fires.
Reported, not part of the verdict: per-mode table, AUC of the number of modes, Numerical-only verdict, a hand audit of
20 seeded matched traces (disagreements reported, nothing re-scored), and HyperAgent / SWE-bench Lite (30 traces,
outcomes from SWE-bench's `20240925_hyperagent_lite1` results; same-run link undocumented, so descriptive only).

Operating characteristics (`e8c_rule_power.log`, 200 simulations, 206 traces, pass rates 0.15 / 0.30 / 0.45): one real
detector among descriptive modes → DIAGNOSTIC 87 / 94 / 97 %; all modes descriptive → DESCRIPTIVE 100 %; an annotator
that marks almost nothing (pass-fire 0.5 %, fail-fire 2 %) → MIXED 74 / 90 / 95 %, falsely DIAGNOSTIC 26 / 11 / 5 %.
The last is the rule's known weakness at low pass rates: a rare mode with zero pass fires can certify on fail fires
alone. If the verdict is DIAGNOSTIC, the certified mode's fire count is read against it.

### E8c — result (2026-12-14, $0; `docs/round-r-data/e8c_result.json`, aggregates only): **MAST-DIAGNOSTIC**, 1.4 **UNTESTABLE**

- Outcomes: 206 traces, 187 matched (7 unmatched, 12 ambiguous, 0 unparsable gold, 0 without a boxed answer);
  104 pass / 83 fail. Scorer audit: 20 seeded traces read by hand, 1 disagreement (an unordered age triple scored as a
  fail; the answer is right). Not re-scored, per plan.
- Verdict MAST-DIAGNOSTIC: four modes certified — 1.5 Unaware of Termination Conditions (11 fail / 2 pass, lift +0.11
  [0.04, 0.20]), 2.2 Fail to Ask for Clarification (13 / 2, +0.14 [0.06, 0.22]), 2.3 Task Derailment (23 / 3, +0.25
  [0.15, 0.35]), 2.5 Ignored Other Agent's Input (18 / 4, +0.18 [0.08, 0.28]). The weakness flagged in the plan (a rare
  mode certifying on fail fires alone) does not apply: each has 13–26 fires, 2–4 of them on passes.
- Any-mode pass-fire **51.0 %** (lower bound 41.4 %), fail-fire 84.3 %; AUC of the number of modes 0.76. The four most
  frequent modes fire on 19–29 % of passes: 2.6 (56 / 30), 3.3 (59 / 25), 1.1 (46 / 30), 3.2 (35 / 20); all have a
  lift lower bound above 0 but fail the pass-fire bound.
- 1.4 Loss of Conversation History: 3 fail / 0 pass fires → UNTESTABLE. E8b's one certified mode is neither replicated
  nor contradicted.
- Numerical answers only (160 traces, 92 / 68): same verdict, same four modes, pass-fire 47.8 %, AUC 0.75.
- HyperAgent / SWE-bench Lite (descriptive): 28 of 30 traces carry an instance id, none is in the submission's
  resolved list, so there are no passes and nothing to read (MAST's sample, or a different run than the submission).
- Reading: on a second MAST system, model and benchmark, the referee certifies several modes, all rare; the frequent
  modes describe behaviour that half the successes show. E8b's verdict is no longer the only diagnostic MAST result,
  but its specific mode is not the one that replicates. The paper's claim narrows from "certified codes are rare" to
  "the codes that certify are rare ones; the frequent ones fire on successes".

### E6 — second labeller (2026-12-16, $0; `docs/round-r-data/e6_result_2labellers.log`)

- Second human labeller, `docs/e6-human-check/labels-glitch.xlsx`: independent of the first and blind to outcomes, as
  confirmed by the owner (2026-12-16). Same script, same planned reading; an earlier copy of this labeller's workbook
  with the same 80 labels and differently worded evidence / comments is kept outside the public repository.
- Second labeller: primary present **60.0 %** [46.7, 71.7] (36 / 23 / 1 unclear), controls 90.0 % → **BOTH**, the same
  verdict as the first (61.7 %). By task: bfcl 3, hotpot 10, hover 6, ifbench 6, toolhop 11 of 12.
- Agreement: 76 of 80 labels (95.0 %), Cohen's **κ 0.888** [0.770, 0.974] (4000 item resamples); primary rows only
  0.865. Disagreements: E6-014, E6-016, E6-059, E6-080. Both present on 35 of 60 primary pairs, at least one on 38;
  pooled present share 60.8 % [48.3, 73.3].
- The "one labeller" limitation is replaced by "two labellers, κ 0.89, 60 primary pairs".
