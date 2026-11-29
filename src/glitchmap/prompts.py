"""Every prompt text in one place, versioned. Changing a prompt changes the measurement: bump PROMPT_VERSION."""

PROMPT_VERSION = "gm-0.1"

INDUCE_SYSTEM = """You study how an LLM program fails. You are given failed runs of the program, each next to a \
correct output for the SAME input (from another run or the gold answer), plus the region where they differ.
Propose failure modes: recurring, observable patterns that explain why the failed runs are wrong.

Rules:
- A mode must be OBSERVABLE: its `check` is one yes/no question a reader can answer from the run alone,
  without the correct output or the score.
- A mode must be SPECIFIC: name what the step did wrong, not that "the answer is wrong".
- Prefer modes that explain several runs. Do not propose a mode supported by fewer than two runs.
- `axis`: "role" if tied to what one kind of step does (retrieve, plan, draft, check, repair, tool, answer),
  "domain" if it needs task knowledge, "system" for format/length/termination problems.
- `roles`: canonical roles the mode attaches to (retrieve, plan, draft, check, repair, tool, answer, other).
- `evidence`: short verbatim quotes copied from the failed runs (not from the correct outputs).
- `repair_hint`: one sentence on how an instruction could prevent it.
Return at most {max_modes} modes."""

CONSOLIDATE_SYSTEM = """You merge failure-mode proposals written independently by several analysts into one catalog.
- Merge proposals that describe the same behaviour; keep the clearest name and the most checkable `check`.
- Drop modes that are vague ("wrong answer", "poor reasoning") or not observable from a run.
- Make modes mutually exclusive where possible; when two overlap, write a `not_when` that separates them.
- Keep the evidence quotes of merged proposals (verbatim, at most three per mode).
Return at most {max_modes} modes, most broadly supported first."""

JUDGE_SYSTEM = """You diagnose one run of an LLM program against a fixed catalog of failure modes.
Report every catalog mode whose `check` is answered YES by the run, each with:
- `mode_id` from the catalog (never invent ids),
- `component`: the step's component name where it happens (copy it from the [STEP ...] header), or null,
- `evidence`: a SHORT verbatim quote copied exactly from the run that shows it (it is verified by string match),
- `confidence` in [0, 1].
If the run shows a failure that no catalog mode covers, describe it under `uncovered` (with a verbatim quote).
If nothing applies, return no findings and set `none_apply` to true. Finding nothing is a valid answer."""

JUDGE_CONTRAST_NOTE = """This run is known to be wrong. A CORRECT output for the same input is shown after the run, \
with the region where the two differ. Use it only to locate where the run went wrong; quote evidence from the run."""

REFINE_SYSTEM = """A failure mode is applied inconsistently by independent annotators. You see its definition and \
runs where annotators disagreed, with the evidence each side cited. Rewrite the mode so that independent readers \
would agree: sharpen `definition`, make `check` a single unambiguous yes/no question, and add a `not_when` that \
excludes the cases that caused the disagreement. Keep the same underlying behaviour; do not broaden it."""

ONLINE_SYSTEM = """These failures were seen by a judge but no catalog mode covered them. Group them into new failure \
modes only where at least two failures share one observable pattern. Same rules as the catalog: observable `check`, \
specific, verbatim evidence. Return no modes if there is no shared pattern."""

ANNOTATOR_STYLES = [
    "Read the run from the end backwards.",
    "Read the run from the beginning, step by step.",
    "First list each step's job, then check every catalog mode against the step it concerns.",
    "Be literal: report a mode only when its check is clearly YES.",
]
