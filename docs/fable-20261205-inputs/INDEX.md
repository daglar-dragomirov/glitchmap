# Inputs for the 2026-12-05 GLITCHMAP verdict

Raw outputs of the task-map round (orx project glitchmap, d1396446), copied from the server run checkouts.
Rules fixed before each run and the per-run interpretation are in `docs/SCREENS.md`; the round summary is
`docs/TASKMAP-ROUND-20261205.md`.

| run | node | orx exp | what | verdict |
|---|---|---|---|---|
| 323267fc | P1 | d3fe8209 | randomized repair test (parent fixed, dead vs hard row) | SUPPORTED |
| f2da5116 | P2 | 41f0d5c7 | whole GEPA with the carried-map evaluator vs G3 plain | STOP EVALUATOR CONSUMER |
| 4c897ac4 | A1 | 3bbb6fd1 | re-read of never-solved PARETO rows (labels: experiments/screens/data/a1_labels.json) | measured |
| dba8e2f3 | A2 | b0882282 | selection with / without defect rows (no model calls) | REPORTING ONLY |
| e0bab3e2 | P5b | a5a48500 | whole GEPA, fixability sampler + one hard row per minibatch | REJECT |
| 53305fef | P5a | 1a5e2cb8 | whole GEPA, fixability sampler (no dead rows) | REJECT |

Each folder: `node.json` (committed node config), `summary.json` (result block, machine-readable),
`runs/<mode>/<dataset>/result.json`, `wrapper_tail.log` (last 20 kB of the run log, incl. the result block).
P5a's first attempt (run 40725f57) was stopped by a 429 burst and is not included.
