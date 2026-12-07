# GLITCHMAP 2.1 — the carried task map: what the tree showed (2026-12-04 / 05)

All numbers are quoted from each run's `=== GLITCHMAP SCREEN RESULT ===` block. Rules were fixed in
`docs/SCREENS.md` before each run. Every run used GLM 5.3 Flash on wafer/us for every role, with one seed.

## Tree

```
G4u-r (ADOPT, 77c13de7)
├── P1  randomized repair test ............ SUPPORTED   run 323267fc  $1.56
│   ├── P5a sampler: no dead rows ......... REJECT      run 53305fef  $4.24 (+$2.67 stopped run 40725f57)
│   └── P5b sampler: + one hard row ....... REJECT      run e0bab3e2  $4.19
├── P2  GEPA with the carried evaluator ... STOP EVALUATOR CONSUMER  run f2da5116  $14.46
└── A1  solvability audit ................. measured    run 4c897ac4  $0.10
    └── A2 selection without defects ...... REPORTING ONLY  run dba8e2f3  $0
```

## Findings

| node | question | headline |
|---|---|---|
| P1 | Is a failure on a hard row repaired more often than on a dead row, with the parent held fixed? | Dead rows were repaired 6.6 % / 3.2 % of the time, hard rows 36 % / 27 % (HotpotQA / HoVer). Ratio CIs: [3.7, 8.8] and [5.6, 14.6]. N2 later showed half of this is re-roll; the proposer's own share is +13–16 pp. |
| P2 | Does a map carried from earlier runs let GEPA read fewer rows without distortion? | Estimates were accurate (rmse 0.67 / 1.66 pp). Throughput was ×1.88 / ×1.49 against a required ×1.6. DEV lower bounds were −3.33 / −8.0 pp. The evaluator consumer is stopped. |
| A1 | Are the rows no GLM candidate solves defects of the item? | HotpotQA: 30 of 36 are item defects (17 gold-format, 13 ill-posed), so about 10 % of PARETO cannot be scored. HoVer: 18 of 21 are genuine misses of an unnamed bridge entity. IFBench: 3 of 3 have contradictory instructions. |
| A2 | Does selection change without those rows? | The returned program changed in 0 of 24 saved runs. Defects only rescale scores, so they matter for reporting, not selection. |
| P5a | Whole GEPA runs, sampler keeps dead rows out | Best PARETO +2.34 / 0.0 pp. DEV +1.0 / −1.33 pp. The HoVer DEV bound is −6.0. |
| P5b | Same, plus at least one hard row | Best PARETO +1.34 / +3.0 pp. DEV −1.0 / +3.33 pp. The HotpotQA DEV bound is −4.33. |

**Across the four whole sampler runs:**
- The best PARETO score is higher than or equal to G3 plain every time, by +1.67 pp on average.
- The DEV differences average +0.5 pp, and every interval contains zero.
- With one seed and 300 DEV rows, the paired interval is about ±3.3 pp, so a −3 pp bound cannot separate a 1–2 pp gain from zero.
- Three nodes in a row failed their rules (P2, P5a, P5b), so by the orx stopping rule this line stops.

## The configuration that holds today

| part | status | evidence |
|---|---|---|
| `FailureMap` + `estimate(..., audit_shift="js")` | keep | 20–35 % lower error than a random subset of the same size (67 saved runs) |
| `TaskMap` as a store of per-row counts across runs | keep | per-row solve rates correlate 0.91–0.95 between runs |
| `TaskMap.ceiling` + defect labels (reporter) | keep, as the default report | A1, A2 |
| `make_fixability_sampler` (proposer) | available, not the default | P1 supported; P5a/P5b: never hurt PARETO, DEV unresolved |
| `CarriedMapPolicy` (evaluator) | experimental, not recommended | P2 |
| map-planned MIPROv2 trial score (G4u-r) | adopted by its rule; a constant does almost as well | audit of G4u |

## Open questions

1. Is the sampler's +1–2 pp real? That needs more seeds per arm (the standing default is one seed). Alternatively, use a pooled test over many tasks.
2. HoVer's dead rows are unretrieved bridge entities. That is a target for the program (retrieval), not for the map.

## Corrections (2026-12-05 review and round N)

- "Higher than or equal every time, +1.67 pp": these are four dependent comparisons against two baseline draws, each
  under one run-to-run standard deviation.
- "Three nodes in a row failed, so the line stops": the P5 rule could not pass at one seed (A/A pass rate 10.9 %). The
  line stops because the sampler's expected effect is +0.01 to +0.04 pp.
- What followed is round N in docs/SCREENS.md: the fate layer and the taxonomy referee (N1 GLITCHMAP WINS, N3 HOLDS).
