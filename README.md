<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/lockup-dark.png">
    <img src="assets/lockup-light.png" alt="GLITCHMAP" width="600">
  </picture>
</p>

<p align="center">
Certified, contrastive, online failure taxonomies for optimizing LLM programs
</p>

<p align="center">
  <a href="docs/ANALYSIS.md"><b>Analysis vs AdaMAST</b></a> &nbsp;|&nbsp;
  <a href="docs/RIDER-INTEGRATION.md"><b>RIDER-4D integration</b></a> &nbsp;|&nbsp;
  <a href="docs/PLUGIN-DESIGN.md"><b>Plugin design</b></a> &nbsp;|&nbsp;
  <a href="#results"><b>Results</b></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.13-A0000C?labelColor=0A0A0B&logo=python&logoColor=white" alt="Python 3.13">
  <img src="https://img.shields.io/badge/status-research%20preview-A0000C?labelColor=0A0A0B" alt="status">
  <img src="https://img.shields.io/badge/tests-21%20passed-A0000C?labelColor=0A0A0B" alt="tests">
</p>

---

## Results

Smoke test only (2026-11-29): does the whole loop run on an open model, within budget? A tiny constrained-writing
task with a deterministic checker (exact word count, required / forbidden words, case, punctuation), two program
forms (one-call `pipeline`, `assembled` draft + repair), every role on GLM 5.3 Flash (OpenRouter, open-inference).
90 items split 30 / 30 / 30: induce, certify, DEV. One mutation of the pipeline instruction.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/chart-smoke-dark.png">
    <img src="assets/chart-smoke-light.png" alt="Smoke test: parent, plain reflection, reflection + GLITCHMAP plan" width="820">
  </picture>
</p>

| | parent | plain reflection | **+ GLITCHMAP plan** |
|---|---|---|---|
| DEV pass rate, % (30 items × 2 samples) | 68.3 | 86.7 | **90.0** |
| vs parent, pp [95 % CI] | | +18.3 [+1.7, +35.0] | **+21.7 [+6.7, +38.3]** |
| vs plain reflection, pp [95 % CI] | | | +3.3 [−6.7, +13.3] — not significant |

| Taxonomy (certified blind on 30 held-out items, 3 annotators) | |
|---|---|
| modes induced from contrast pairs | 8 (+5 deterministic signals) |
| certified | 1 — *word count does not match the required count*: κ 0.91 [0.75, 1.00], lift +0.75 [+0.46, +0.91] |
| provisional | 7 (κ lower bound < 0.40 or too little support); e.g. *no verification step*: lift +0.48 but κ 0.48 [0.26, 0.69] |
| coverage of failed runs by certified modes | 0.75 [0.47, 0.91] (12 failed / 48 passed runs) |
| AdaMAST-style macro κ over used codes, same data | 0.57 |
| judge calls saved by triage when diagnosing | 48 of 60 runs skipped (80 %) |
| causal check of the targeted mutation | targeted items +0.19 [+0.15, +0.23], other −0.01 [−0.04, +0.01] → *fixed* |
| total cost, every call | **$0.090**, 758 calls, 236 s |

Read it as: the pipeline works and is cheap. The targeted child beat its parent with a CI above zero, and the causal
check attributes the gain to the targeted items; against plain reflection the difference is +3.3 pp with a CI that
includes zero, so there is no claim yet. Evidence: [`results/smoke-20261129/`](results/smoke-20261129/)
(`summary.json`, `taxonomy.json`, all traces, the run log). Script: `experiments/smoke_constraints.py`.

## What is GLITCHMAP?

A prompt optimizer (GEPA, MIPROv2, RIDER-4D) learns from *what went wrong* in its program's runs. AdaMAST showed
that naming recurring failures — a learned failure taxonomy — makes that signal better than raw scores or
free-text critiques. GLITCHMAP is a re-design of that idea for optimizer loops, built around five rules:

1. **Learn from contrast.** A failure is localized by the nearest correct output on the same input (another
   candidate, another program form, or the gold answer) and the first step where the two runs diverge.
2. **Certify each mode, out of sample.** A mode drives mutations only if independent annotators agree on it
   (per-mode κ, lower CI bound) *and* it fires more on failed than on correct runs (lift, lower CI bound).
3. **Keep learning.** Failures no mode covers become candidate modes; silent modes retire; every change is
   versioned with a lineage.
4. **Fix what pays.** One mode per mutation, chosen by expected gain (prevalence × score lost × learned fix
   probability) — and plain reflection competes as an arm, so useless diagnosis switches itself off.
5. **Check that the fix was a fix.** After each mutation, a difference-in-differences test compares the items
   where the mode fired with the rest.

Plus: evidence quotes are verified against the run (hallucinated findings are dropped), deterministic signals
(empty, truncated, error, refusal, loop) cost no model call, and passing runs are not judged (cheap mode).

## Install

```bash
uv add glitchmap                  # local: uv pip install -e C:/projects/glitchmap
uv add "glitchmap[dspy]"          # with the DSPy adapter
```

## Quickstart

```python
from glitchmap import Glitchmap, OpenRouterLLM, Trace, Step

llm = OpenRouterLLM("z-ai/glm-5.3-flash", provider="open-inference")   # reads OPENROUTER_API_KEY
gm = Glitchmap(llm, task="hotpotqa", task_description="multi-hop QA over Wikipedia")

gm.fit(seed_traces, cert_traces=heldout_traces)   # induce from contrast pairs, certify blind on held-out runs
diags = gm.diagnose(batch)                        # triage + contrast-aware judge, verified evidence
plan = gm.plan(batch, diags, components=["summarize1", "answer"])
print(plan.mode_id, plan.rationale)
print(plan.feedback)                              # append to your reflection prompt

verdict = gm.record_outcome(plan, parent_scores, child_scores)   # causal check -> learned fix probability
gm.observe(batch, diags)                          # online taxonomy update
gm.taxonomy.save("taxonomy.json")                 # versioned, with lineage and certification numbers
```

A `Trace` is one run of one program form on one input: `inputs`, `output`, `score`, `gold`, and `steps`
(`Step(component, inputs, output, error)`). Runs that share an `input_key` are contrasted.

### With GEPA / DSPy

```python
from glitchmap.integrations.gepa import GlitchmapEnricher       # reflective_dataset_enricher protocol
from glitchmap.integrations.dspy import DiagnosticFeedback, trace_from_dspy

# patched gepa (hook from the GEPA team's companion repo):
gepa.optimize(..., reflective_dataset_enricher=GlitchmapEnricher(gm))

# stock dspy.GEPA: a feedback metric that carries the current plan
fb = DiagnosticFeedback(metric, gm)
dspy.GEPA(metric=fb, ...)
```

### Offline CLI (trace files, JSONL in the `Trace` format)

```bash
glitchmap fit --traces seed.jsonl --cert heldout.jsonl --out taxonomy.json --task hotpotqa
glitchmap diagnose --taxonomy taxonomy.json --traces batch.jsonl --out diagnoses.jsonl --triage failures
glitchmap show taxonomy.json      # modes, status, prevalence, lift and kappa with intervals
```

A live plugin form for Claude Code / Codex (episodes from the agent's own session, certified the same way, with
randomized reminders for a causal check) is designed but not built: [docs/PLUGIN-DESIGN.md](docs/PLUGIN-DESIGN.md).

## How it works

| Stage | What | Module |
|---|---|---|
| Contrast | pair each failed run with a correct output on the same input; word-level diff; first divergent step aligned by canonical role | `contrast.py`, `roles.py` |
| Induce | several independent proposers on stratified subsets of contrast pairs → one consolidation | `induce.py` |
| Certify | ≥ 2 annotators (models and/or reading styles), blind; per-mode κ + bootstrap CI, lift + Newcombe CI, prevalence + Wilson CI; refine the modes annotators split on; repeat | `certify.py`, `stats.py` |
| Diagnose | signals in code; triage (`failures`, `all`, label-free `disagreement`); judge with optional contrast; quotes verified | `signals.py`, `judge.py` |
| Plan | Thompson sampling over expected gain, plain-reflection arm included | `planner.py`, `feedback.py` |
| Verify | paired difference in differences, bootstrap CI, verdict fixed / harm / no effect / inconclusive | `causal.py` |
| Evolve | uncovered → candidate modes; silent → retired; `transfer(task)` carries role and system modes as provisional | `engine.py`, `taxonomy.py` |

The point-by-point comparison with AdaMAST, the weak spots it addresses and how each change is to be measured:
[docs/ANALYSIS.md](docs/ANALYSIS.md).

## Status

Research code. The smoke test shows the machinery works end to end on an open model within cents; it is **not**
evidence that GLITCHMAP improves an optimizer. The experiments that would are planned in
[docs/RIDER-INTEGRATION.md](docs/RIDER-INTEGRATION.md) (DEV split only; TEST once, at the end).

## Credits

GLITCHMAP re-designs ideas from AdaMAST (Cemri, Cojocaru et al., 2026, <https://www.alphaxiv.org/abs/2607.16387>)
and MAST (Cemri et al., 2025, <https://www.alphaxiv.org/abs/2503.13657>), and plugs into GEPA (Agrawal et al., 2025,
<https://www.alphaxiv.org/abs/2507.19457>) and [DSPy](https://github.com/stanfordnlp/dspy). No code from these
projects is included.

License: MIT (to be confirmed by the author).
