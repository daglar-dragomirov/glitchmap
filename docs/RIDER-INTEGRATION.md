# Integrating GLITCHMAP into RIDER-4D

Target: row 3 of the RIDER-4D design (`docs/DESIGN-RIDER4D-20261110.md` on the server) —
*"Diagnostic mutations (improved AdaMAST): failures classified into a learned failure taxonomy shared across forms;
a mutation targets the most frequent failure; contrast of a correct vs an incorrect output."*

GLITCHMAP implements that row, with one deliberate change: the target is chosen by **expected gain** (with a
plain-reflection arm), not by frequency alone; frequency stays available as `Planner(policy="frequency")` for the
ablation. Status in the paper: a component, kept only if its ablation shows a gain (user decision, 2026-10-30).
GEPA + AdaMAST is not a comparator (dropped 2026-10-30); AdaMAST is cited as the source of the idea.

## 1. Where it sits in the loop

```
              ┌────────── RIDER-4D search iteration (per form f chosen by the form bandit, row 2) ──────────┐
 parent P_f ─►│ run P_f on minibatch B (all three forms run on B when the multi-form step needs them)         │
              │   └─► traces T (form = pipeline | agent | assembled, steps = predictor calls / agent turns)   │
              │ gm.diagnose(T)            triage: signals → skip passes → judge failures with contrast        │
              │ gm.plan(T, D, components_of(P_f))  → MutationPlan(mode, component, feedback) or plain arm      │
              │ reflection LM rewrites component  ← its usual feedback + plan.feedback                        │
              │ child C_f on B → certified early rejection (row 4) may stop it here                           │
              │ gm.record_outcome(plan, scores_P(B), scores_C(B))   causal check → θ update                    │
              │ gm.observe(T, D)          uncovered → candidate modes; silent modes retire                    │
              │ if gm.needs_certification(): gm.certify(cert_pool)   (every K iterations, not every step)      │
              └──────────────────────────────────────────────────────────────────────────────────────────────┘
```

- **Contrast comes free in RIDER**: the three forms run on the same inputs, so a failed pipeline run almost always
  has a correct agent/assembled run on the same item (and FIT items have gold). This is exactly the "contrast of a
  correct vs an incorrect output" in the design row.
- **Shared across forms**: modes attach to canonical roles; per-form prevalence (`stats.by_form`) tells the form
  bandit (row 2) which form a mode hurts most. A mutation of form f only targets modes that fired in f's runs.
- **Row 4 interplay**: a child rejected early still yields a causal outcome on the items it ran (the rejection
  reads the same paired scores).
- **Row 6 (TRIBES at the output)** is unaffected; GLITCHMAP acts only during search.
- **Row 8 (certified decisions)**: GLITCHMAP's certification (κ lower bound, lift lower bound) and causal verdicts
  are stated tests, consistent with the "certified optimizer" story.

## 2. Interfaces

```python
from glitchmap import Glitchmap, Config, OpenRouterLLM, Planner, Trace, Step

llm = OpenRouterLLM("z-ai/glm-5.3-flash", provider="open-inference", reasoning_effort="low")
gm = Glitchmap(llm, task="hotpotqa", config=Config(max_workers=16, triage="failures"))

gm.fit(fit_traces, cert_traces=fit_holdout_traces)    # once per task, before the search
diags = gm.diagnose(minibatch_traces)                 # each iteration
plan = gm.plan(minibatch_traces, diags, components=list(parent.components))
child = reflect(parent, extra_feedback=plan.feedback) # RIDER's own reflection step
verdict = gm.record_outcome(plan, parent_scores, child_scores)
gm.observe(minibatch_traces, diags)
gm.taxonomy.save(run_dir / "taxonomy.json")           # + lineage, versioned; goes to the R2 ledger
```

Trace adapter: `glitchmap.integrations.dspy.trace_from_dspy(example, prediction, dspy_trace, score=..., names=...)`
for DSPy forms; agents give one `Step` per tool call / turn. For a stock `dspy.GEPA` baseline with diagnosis
(not a RIDER arm, only for checks) use `DiagnosticFeedback(metric, gm)`; for patched gepa the enricher
`GlitchmapEnricher(gm)` has the companion repo's protocol.

Evidence: every run writes `taxonomy.json` (with lineage and certification), the per-iteration plans and verdicts,
and `gm.cost()` into `summary.json`, so the RIDER result block can print GLITCHMAP's share of cost.

Models: GLM 5.3 Flash on open-inference for every GLITCHMAP role (rule of 2026-10-29). Annotator diversity is by
reading style; a second model for annotators only with the user's explicit OK.

## 2a. What the GEPA-level comparison already says (2026-11-30)

Run on RIDER's anchor conditions (README, `results/xm-20261130/`): on GLM 5.3 Flash, neither GEPA + AdaMAST nor
GEPA + GLITCHMAP differs measurably from GEPA (pooled over 900 DEV items: −0.1 [−2.1, +1.9] and +0.6 [−1.5, +2.8] pp).
For row 3 of the RIDER design this means: diagnostic mutations are not a source of gain by themselves on GLM; their
value in RIDER would have to come from the multi-form setting (contrast across forms, form-specific modes feeding the
form bandit), which this comparison did not exercise. E1 below is therefore the deciding experiment; if it is null,
row 3 stays an analysis tool (cheap: it abstains when nothing certifies) and is not claimed as a gain.

## 3. Experiments (DEV only; TEST opened once for the finished method)

Splits follow RIDER's protocol: induction on FIT, certification on a held-out part of FIT, search on FIT/PARETO as
RIDER already does, every comparison reported on **DEV**. TEST is never touched by these experiments.

| ID | Question | Design | Readout | Est. cost |
|---|---|---|---|---|
| E0 | Do certified modes hold out of sample? (no optimizer) | Replay on saved RIDER traces of 2 tasks: fit on FIT, measure lift/κ of certified vs provisional modes on fresh FIT items; transfer HotpotQA → HoVer | out-of-sample lift CI; re-certification rate after transfer | ~$0.5 |
| E1 | Does row 3 help RIDER's search? | RIDER loop (rows 1,2,4,5) ± GLITCHMAP, same metric-call budget, HotpotQA + IFBench (the blog's tasks; HotpotQA is where S5 lost), 1 seed (new-dataset rule) | DEV paired bootstrap vs RIDER without row 3; GLITCHMAP $ reported separately and within budget | ~$4–6 |
| E2 | Which part carries it? | Ablations on the E1 winner task: (a) contrast off, (b) frequency targeting, (c) all findings into reflection (AdaMAST/companion style), (d) frozen taxonomy, (e) triage "all" | DEV delta per ablation; judge calls per mutation | ~$6–8 |
| E3 | Robustness | 2nd seed where E1/E2 is borderline; then 3rd task (HoVer) | same | ~$3–5 |

Stop rule (RIDER standard): if E1 shows no gain with CI excluding harm on both tasks, row 3 is dropped from the
paper and stays as an analysis tool. If it harms, the planner's plain arm should already have learned to avoid
diagnosis; report θ_none vs θ_modes as part of the evidence.

Cost basis (measured in the smoke test, GLM 5.3 Flash via open-inference at $0.04 / $0.40 per Mtok): GLITCHMAP's
own calls cost $0.057 for induction + two certification rounds (3 annotators × 60 runs) + diagnosis, about
$0.00015 per judge call on short traces; RIDER traces are ~5–10× longer, so budget ~$0.001 per judge call. Per
iteration the judge sees ≤ ~5 failed runs, so GLITCHMAP adds well under a cent per iteration; a fit on 60–120
traces is ~$0.1–0.5.
The bulk of E1–E3 cost is the RIDER runs themselves. **Every run above needs a cost estimate and the user's OK
before launch** (this repository's rule for anything beyond a smoke test).

## 4. Integration steps in the RIDER code (on the server, by the RIDER session, not from here)

1. Add `glitchmap` as a path/git dependency of rider-4d (`uv add`), pinned by commit.
2. Write the trace adapter for RIDER's three forms (pipeline predictors, agent turns, assembled draft/review).
3. Insert `diagnose → plan → (reflection gets plan.feedback) → record_outcome → observe` into RIDER's mutation step;
   config switch `diagnostic_mutations: {enabled, policy, contrast, triage, online}` in `configs/experiment.yaml`
   so every E1/E2 arm is a committed config (cardinal rule 3), launched with `scripts/launch_node.py`.
4. Preflight: one live diagnose + plan on two instances.
5. Ledger: taxonomy.json, plans, verdicts → R2 with the run.
