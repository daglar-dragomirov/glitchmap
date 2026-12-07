# E6 — human check of failure codes

Question (docs/GLITCHMAP-VENUE-FABLE-20261206.md, E6): when a failure code fires on a **passing** run, is the
behaviour the code names really in the trace? "Present" on passing runs means the codes describe behaviour, not
failure (the paper's thesis). "Absent" means the judge hallucinates.

## What is here

- `labels-template.xlsx` — the workbook. Sheet `Instructions` (English and Russian), sheet `Items`: 80 rows, one per
  (trace, code) pair, yellow columns `LABEL` (present / absent / unclear), `EVIDENCE`, `COMMENT`, `MINUTES`.
- `traces/E6-xxx.txt` — the trace of each row, exactly as the judge read it (score-blind).
- `items.jsonl` — the same rows as JSON.

The items come from R1's arm A2: Luna-built AdaMAST taxonomy and the GPT-6 Luna judge, score-blind, on the five tasks
(HotpotQA, HoVer, IFBench, ToolHop, BFCL). 60 are primary (a passing run with a code from read 1; 12 per task, at most
3 per code per task) and 20 are controls (a failing run; 4 per task), shuffled together. Built by
`docs/round-r-data/e6_sample.py` (seeded) and `docs/round-r-data/e6_workbook.py`.

## How to label

1. Each labeller copies `labels-template.xlsx` to `labels-<name>.xlsx` and fills it alone; no discussion of rows until
   both are done.
2. For each row: read the code's definition (`code_description`, `when_to_use`), open the trace file, decide whether the
   behaviour is there **by the code's own definition**. Whether the task was solved is not given and does not matter.
3. About 3–4 minutes per row for QA traces, longer for ToolHop / BFCL (see `trace_chars`); about 4–5 hours in all.

## Not for labellers

The key (which rows passed, read 2, arm) is `docs/round-r-data/e6_key.json`, kept outside this folder. Do not open it,
nor `docs/round-r-data/r1/*/judgments.jsonl`, before labelling is finished.

## Analysis (after labelling)

Per labeller and pooled: share `present` on primary rows with a bootstrap interval; the same on controls; Cohen's κ
between the two labellers; per task and per code family. Planned reading: present ≥ 70 % on primary rows → the codes
describe real behaviour that is not failure; present ≤ 30 % → the judge hallucinates; in between → both, by code.
