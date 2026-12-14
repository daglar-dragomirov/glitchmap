# Prompt for Fable 5.2 (xhigh): independent model check of E6

Copy everything below the line into a new session whose working directory is your own (not the GLITCHMAP repository).
This is the owner's private cross-check only; its labels are not paper evidence and are not used as a second labeller.

---

You are doing an independent labelling task for a research project. Work alone and carefully; there is no time limit.

**Input (read-only; never write or change anything there):**
- Folder `C:\projects\glitchmap\docs\e6-human-check\`
  - `README.md` — what the task is;
  - `labels-template.xlsx` — sheet `Instructions` (the labelling rules) and sheet `Items` (80 rows);
  - `traces\E6-001.txt` … `traces\E6-080.txt` — one trace per row;
  - `items.jsonl` — the same 80 rows as JSON (`item`, `task`, `code`, `code_name`, `code_description`, `when_to_use`,
    `trace_file`).

**Do not open** any other `labels-*.xlsx` in that folder (for example `labels-human.xlsx` — another labeller's
answers; only `labels-template.xlsx` is yours to read), `C:\projects\glitchmap\docs\round-r-data\e6_key.json`,
`e6_result.log`, anything under `C:\projects\glitchmap\docs\paper\`, `SCREENS.md`, `RESULTS-E1-E8.md`, anything under
`C:\projects\glitchmap\docs\round-r-data\r1\`, or any other file of the repository beyond the folder above. They
reveal which runs passed and which codes the judge gave; your labels must not depend on them. Do not try to infer
whether a run solved its task.

**Task.** For each of the 80 rows: read the code's definition (`code_description` and `when_to_use`), read the whole
trace file, and decide whether the behaviour the code describes is present in the trace **by the code's own
definition**:
- `present` — you can point to a step where it happens;
- `absent` — it is not there, or only something the definition excludes;
- `unclear` — the trace or the definition does not allow a decision.

For every row also give `EVIDENCE` (the step, as `[STEP k of n]`, and a short quote of at most 25 words) and a one-line
`COMMENT` when useful (for example "behaviour present but harmless to the answer", "the code describes style, not a
failure", "definition too vague to apply"). Leave `MINUTES` empty.

Label every row independently. Do not change your earlier labels after seeing later rows, except to fix a clear
mistake, and say so in `COMMENT` if you do.

**Output — write into your current working directory (whatever it is), nowhere else:**
1. `labels-fable.xlsx` — a copy of `labels-template.xlsx` with the yellow columns `LABEL`, `EVIDENCE`, `COMMENT` filled for
   all 80 rows, other columns unchanged.
2. `labels-fable.csv` — columns `item,label,evidence,comment`, UTF-8.
3. `summary-fable.md` — counts of present / absent / unclear overall and per task, the codes you found hardest to apply
   and why, and any row where the code's definition itself seemed defective. No guesses about pass / fail.

When done, print the three file paths and the overall counts.
