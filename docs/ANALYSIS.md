# AdaMAST vs GLITCHMAP — analysis

Sources read for this document (2026-11-29):

- **AdaMAST paper** — M. Cemri, A. Cojocaru, M. Pan, S. Liu, S. Agarwal, A. Krentsel, J. Tang, K. Ramchandran,
  J. E. Gonzalez, M. Zaharia, A. Dimakis, I. Stoica. *Fantastic Adaptive Taxonomies and How to Use Them.*
  arXiv preprint, 2026. <https://www.alphaxiv.org/abs/2607.16387> (v2; no venue stated).
- **MAST** — M. Cemri, M. Z. Pan, S. Yang, L. A. Agrawal, B. Chopra, R. Tiwari, K. Keutzer, A. Parameswaran,
  D. Klein, K. Ramchandran, M. Zaharia, J. E. Gonzalez, I. Stoica. *Why Do Multi-Agent LLM Systems Fail?*
  arXiv preprint, 2025 (v3). <https://www.alphaxiv.org/abs/2503.13657>
- **GEPA** — L. A. Agrawal et al. *GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning.*
  arXiv preprint, 2025. <https://www.alphaxiv.org/abs/2507.19457>
- **GEPA blog post** "Learned Error Diagnosis Improves GEPA's Reflection" (A. Cojocaru, L. A. Agrawal, M. Cemri,
  J. E. Gonzalez, A. G. Dimakis, I. Stoica, M. Zaharia), gepa.dev, dated **2026-10-06**
  (<http://gepa.dev/blog/2026/10/06/named-failure-modes/>). The brief said 2026-08-18; the blog index has no
  August post, the numbers (+2.3 / +8.6 / +9.7 pp) match this one.
- **AdaMAST code** — github.com/multi-agent-systems-failure-taxonomy/AdaMAST (cloned read-only, ~42k lines).
- **Companion code of the blog** — github.com/AndreiBerkeley/gepa-named-failure-modes (cloned read-only; a patch to
  gepa adding a `reflective_dataset_enricher` hook, not in released gepa 0.1.4).
- **RIDER-4D's own evidence** — `PROGRESS.md` on the server, 2026-10-23..30 (S5/S5b, S8).

Citations were opened with `orx paper` (AdaMAST, MAST, GEPA) before entering this list.

## 1. How AdaMAST works

### 1.1 Building the taxonomy (`adamast generate`)

| Stage | What happens | Where in the code |
|---|---|---|
| Normalize | 7 trace formats → canonical JSONL | `core/trace_formats.py` |
| Signals | regex detectors (truncation, errors, refusal, repetition, abrupt end), no LLM | `learning/pipeline/draft.py: TraceSignalExtractor` |
| Domain analysis | LLM describes domain, roles, topology | `SystemDomainAnalyzer`, `TraceStructureExtractor` |
| Draft | three axes: **A** system, **B** role (only when roles differ), **C** domain; two passes per axis; ~17 LLM calls | `CategoryGenerator` |
| Consolidate | cross-axis dedup, structural validation, coverage/overlap fixes | `CrossCategoryDeduplicator`, `TaxonomyChecker` |
| Agreement gate | 4 annotators (Alpha..Delta, **same model**, separate memories), 5 phases per trace: discover errors → reconcile (vote, quorum 2 of 4, ≤ 2 deliberation rounds) → type → assign codes → deliberate | `learning/pipeline/agreement.py` |
| Measure | macro Fleiss κ **over codes that were used**, coverage = share of reconciled errors with any code; bootstrap CI on κ (200 resamples) | `MetricsCalculator`, `CoverageTracker` |
| Refine | low-κ codes get a rewritten definition; learned rules appended to `when_to_use` | `TaxonomyRefiner` |
| Stop | ≤ 5 rounds × 5 stratified traces; accept iff κ ≥ 0.75 and coverage ≥ 0.70, else `review_required` | `EarlyStoppingController` |

In the paper, this gate is the main "certification". In the blog post the taxonomy is **built once and frozen**
(22–28 modes; one-time cost $4–6 per benchmark).

### 1.2 Judging a run

Default "selection" judge: one call per trace, score-blind, every supported code with a quote; trace capped at
6000 chars (head + tail). A "reflection" judge first finds failure points and a causal graph without the
taxonomy, then maps them. Unknown codes are dropped. **Quotes are not verified against the trace.**

### 1.3 Into optimization

- Paper: AdaEvolve architecture search guided by code counts (5–7 codes in feedback); runtime checkpoints in Claude
  Code / SWE-agent; best-of-5 trajectory selection on Terminal-Bench 2.0.
- GEPA blog: the judge (same model as reflection, Sonnet 4.6) judges every rollout of the minibatch; occurrences
  for the component under revision are appended to its reflective examples. Candidate selection unchanged.
  Results on held-out test, 3 seeds, $60/seed: HotpotQA 0.656 → 0.679 (+2.3 pp), IFBench 0.462 → 0.548 (+8.6),
  HoVer 0.559 → 0.657 (+9.7); seed ranges do not overlap.

### 1.4 Cost

Blog: trace collection $1.1–1.9 + taxonomy $3–4 per benchmark (≈3 % of the $180 three-seed budget); the judge is
paid inside the $60 budget, so AdaMAST runs propose fewer candidates (e.g. HoVer 41 vs 65). Paper: 150 judge calls
under $5; generation token cost not reported. On RIDER-4D with GLM 5.3 Flash the official gate took **~1.5 h per
agreement round** with 40 traces and ended `review_required` (κ = 0.456, coverage 0.765; PROGRESS 2026-10-24).

### 1.5 Two delivery modes

AdaMAST ships the same Python runtime in two forms, and they do **not** run the same method.

| | `pip install adamast` (offline) | Plugin for Claude Code / Codex (live) |
|---|---|---|
| Install | `pip install adamast`; CLI `generate`, `judge`, `validate`, `normalize`, `view` | `/plugin marketplace add multi-agent-systems-failure-taxonomy/AdaMAST`, `/plugin install adamast@adamast` (Codex: `codex plugin add`); or the package CLI `adamast claude install` — never both, every event would fire twice |
| What ships | the package | `plugin.json`, a guidance **skill**, **8 lifecycle hooks** (SessionStart, UserPromptSubmit, PostToolUse on every tool, PostToolUseFailure, TaskCompleted, SubagentStop, Stop, SessionEnd), a read-only **taxonomy-worker subagent**, shell/PowerShell launchers |
| Runtime | your Python | on first SessionStart the launcher installs a private `uv` + a version-pinned AdaMAST runtime from the network into the plugin data dir |
| Input | trace files (7 formats) | the agent's own conversation, cut at checkpoints |
| Start taxonomy | learned from traces | a picker per conversation: built-in 14-mode MAST adaptation, a stored taxonomy, or none |
| Who diagnoses | a separate judge call per trace | **the working agent itself**, privately, at checkpoints (end of sub-task, failed tool, subagent return, before the final answer): observe → correlate → map to codes → repair or continue; ≤ 3 repair attempts |
| Gate on the work | none | the Stop hook is a **blocking** final gate: `READY_TO_SUBMIT` / `REPAIR_REQUIRED` must be recorded before the agent may stop |
| Learning | the 4-annotator agreement gate (κ ≥ 0.75, coverage ≥ 0.70) | a background subagent in the host session (no API key; uses the user's host quota) after **5** traces, refinement after 10, then every 20; acceptance = exact-quote verification + **one** support-review subagent — **no κ gate** |
| Lineage | output directory | per-conversation branch; each accepted replacement gets a new immutable id; claims, snapshots and atomic activation make it race-free |
| Monitor | `adamast view` | local dashboard of checkpoints and fired codes |

Observations on the live mode:

- **P1. The live quality gate is weaker than the paper's.** The agreement protocol exists only in the offline path; the plugin
  accepts a taxonomy on quote verification plus a single reviewer from the same host model.
- **P2. Self-diagnosis.** The agent that made the mistake classifies it, in the same context, with no extra call; this is cheap but
  is the most biased reader available.
- **P3. Cost moves, it does not vanish.** No API key, but checkpoints add tokens to the main conversation, learning runs on the
  user's host quota, and a hook fires on every tool call (60 s timeout each).
- **P4. Network bootstrap at session start** installs code into the user's environment on first use — convenient, but a
  supply-chain surface that a research setting (and this project's own rules) would rather avoid.
- **P5. No outcome signal.** In a conversation there is no score; codes are never checked against whether the session actually
  went wrong, so "fires more on failures than on successes" (W4) cannot even be asked.
- **P6. No causal check of reminders.** Whether reminding the agent of a code changes its behaviour is not measured per code;
  the reported runtime gains (Table 3 of the paper) are arm-level.

## 2. Weak spots and what was never tested

| # | Weak spot | Evidence |
|---|---|---|
| W1 | **Agreement ≠ validity.** All 4 annotators are one model; κ certifies self-consistency (the manifest says so: `annotator_model_diversity: "single-model"`). | AGREEMENT_GATE.md; paper |
| W2 | **κ is inflated by construction**: macro over *used* codes only; codes nobody used never lower it; codes rarely used get unstable κ. | `MetricsCalculator.compute_fleiss_kappa` |
| W3 | **Tiny certification sample**: 5 traces per round; the blog itself says κ = 1.0 on 5 traces "does not establish the judge's reliability on held-out data". | blog caveats |
| W4 | **No discriminative check.** A code is never tested for firing more on failed than on correct runs; the judge sees only failed traces during the gate. | agreement pipeline |
| W5 | **Coverage counts any code** for a reconciled error, including a weak catch-all. | `CoverageTracker.record` |
| W6 | **Frozen** in the optimization setting; online refinement exists only in the IDE runtime and is not ablated. | blog; paper §4 |
| W7 | **Score-blind, contrast-free judge**: it never sees what a correct run did on the same input, although the optimizer has it. | judge prompts |
| W8 | **Everything goes to reflection**: all occurrences, no choice of which failure to fix, no memory of which feedback helped. | companion `enricher.py` |
| W9 | **Correlation, not causation**: codes disappear as scores rise (§5.3, "not a causal ablation"). | paper |
| W10 | **Unverified evidence quotes** (hallucinated evidence passes). | judge code |
| W11 | **Cost**: judge every rollout; gate is slow (RIDER: 1.5 h/round on GLM). | blog, PROGRESS |
| W12 | **Domain-bound prompts**: the agreement prompts hard-code solver/checker/refiner/arbiter roles and math-style failure types. | `ErrorDiscovery._annotator_discover` |
| W13 | **Not tested**: transfer of a taxonomy across tasks; across program forms; with a weak open model (all results are GPT-5 / Claude); against "frequency vs value" targeting. | paper, blog |

**RIDER-4D's own negative prior.** A simplified re-implementation (one-pass taxonomy from 30 FIT trajectories,
score-blind judge, findings appended to GEPA feedback; GLM 5.3 Flash) *lost* to plain GEPA on HotpotQA:
S5 −0.030, S5b −0.063 on DEV (PROGRESS 2026-10-23). Whatever the cause (a weak judge model, unverified modes, noise in
the reflection prompt), it shows that diagnostic feedback can hurt, and that a method must be able to **switch
itself off**. That is a design requirement here, not an afterthought.

## 3. GLITCHMAP: what is different, point by point

Each change is a hypothesis with its own measurement; none is assumed to help.

| # | AdaMAST | GLITCHMAP | Hypothesis | How it is measured |
|---|---|---|---|---|
| G1 | Draft from traces of failed runs | **Induction from contrast pairs**: each failed run next to a correct output on the same input (another candidate / form / sample, else gold) plus the deterministic diff and the first divergent step (`contrast.py`) | Modes become more specific and more often actionable | Share of modes certified; κ; fix rate (G6) vs induction from failed runs only (ablation flag `contrast=False`) |
| G2 | Macro κ over used codes, 5 traces/round, one gate | **Per-mode certification** on a held-out set: Fleiss κ with bootstrap CI (decision on the lower bound), **lift** P(fire\|fail) − P(fire\|pass) with Newcombe CI, prevalence with Wilson CI, coverage with Wilson CI (`certify.py`) | Fewer spurious modes; certified modes predict failure on new data | Out-of-sample lift of certified vs non-certified modes; AdaMAST's macro κ reported side by side (`macro_kappa_used`) |
| G3 | Single model, 4 identical annotators | Annotators differ by **reading style** (same model, as the RIDER model rule requires) and by **model** when allowed | Lower self-consistency bias | κ across models vs within model, on the same traces (needs the user's OK for a second model) |
| G4 | Coverage = any code | Coverage counts only **certified** modes + deterministic signals | Coverage stops rewarding catch-alls | Reported both ways |
| G5 | Frozen | **Online**: uncovered findings accumulate and become *candidate* modes; silent modes retire after a window; every change is a lineage event with a version; candidates must pass certification before they drive mutations (`engine.observe`) | Taxonomy keeps up as the program changes (failures shift after each mutation) | Uncovered rate over iterations, frozen vs online |
| G6 | Every finding into reflection | **Targeted plan**: one mode per mutation, chosen by expected gain = fail rate × prevalence × loss × θ, θ ~ Beta posterior of "a mutation aimed at this mode fixed it"; injected only if its sampled fix probability beats that of a **plain-reflection arm** (both learned) (`planner.py`) | Fewer, better-aimed mutations; harmful feedback is abandoned automatically | Accepted-candidate rate, DEV score at equal budget; arm usage over time |
| G7 | Correlational | **Causal check** per mutation: difference in differences of paired per-item score changes, items where the mode fired vs the rest, bootstrap CI; verdict fixed / harm / no effect / inconclusive; feeds θ (`causal.py`) | Separates real fixes from general drift | Share of "fixed" verdicts; agreement of verdicts with later validation |
| G8 | Quotes trusted | **Evidence verified** by normalized string match against the run; unverifiable findings dropped (`judge.verify_evidence`) | Cuts hallucinated findings, especially with a small judge model | Count of rejected findings; κ with vs without verification |
| G9 | Judge every rollout | **Triage**: deterministic signals first; passing runs skipped (except an audit sample for lift); a label-free *disagreement* policy for inference time; optional budget cap (`judge.Triage`) | Same feedback quality for a fraction of judge calls | Judge calls and $ per mutation vs "all" |
| G10 | Roles discovered per system | **Canonical roles** (retrieve, plan, draft, check, repair, tool, answer) so one taxonomy spans pipeline / agent / assembled forms; per-form prevalence; `transfer(task)` carries role and system modes to a new task as *provisional* | One taxonomy serves RIDER's multi-form search; cheaper start on a new task | Re-certification pass rate of transferred modes; per-form prevalence |
| G12 | Plugin: self-diagnosis, blocking gate, single-reviewer learning, network bootstrap (P1–P6) | Planned plugin form: separate background diagnoser, non-blocking by default, same certification as offline, outcome labels from the session itself, randomized reminders for a causal check, no network install — [docs/PLUGIN-DESIGN.md](PLUGIN-DESIGN.md) | Live mode can be certified and causally checked like the offline one | Per-mode lift on session outcomes; reminder-on vs reminder-off sessions |
| G11 | General-purpose CLI, IDE hooks | Small library (~2k lines): plain data model, injectable LLM, GEPA enricher (same protocol as the companion patch), DSPy feedback metric for stock `dspy.GEPA`, cost meter on every call | Easy to put inside RIDER's own loop | — |

What GLITCHMAP does **not** claim yet: that any of G1–G10 improves an optimizer. The smoke test only shows the
machinery runs end to end on GLM within budget. The experiments that would support a claim are in
`docs/RIDER-INTEGRATION.md`.

## 4. Measured head to head (2026-11-30)

GEPA vs GEPA + AdaMAST (the GEPA team's hook, judge and enricher, stock AdaMAST taxonomy) vs GEPA + GLITCHMAP on
HotpotQA / IFBench / HoVer, GLM 5.3 Flash for every role, RIDER-4D's anchor conditions (budgets 6871 / 7051 / 3593
metric calls, valset 300, seed 0), DEV300. Full numbers and caveats: README, `results/xm-20261130/`.

| | AdaMAST − GEPA | GLITCHMAP − GEPA | GLITCHMAP − AdaMAST |
|---|---|---|---|
| pooled over 900 items, pp [95 % CI] | −0.1 [−2.1, +1.9] | +0.6 [−1.5, +2.8] | +0.7 [−1.3, +2.8] |

What this says about the points above:

- **No arm improves GEPA measurably on GLM at one seed.** This matches RIDER-4D's own earlier result (a simplified
  AdaMAST-style judge: −0.030 / −0.063 vs GEPA) and does not reproduce the post's +2.3 / +8.6 / +9.7 pp, which were
  obtained with Claude Haiku 4.5 (task) and Sonnet 4.6 (reflection, judge) and three seeds.
- **W1–W3 (agreement ≠ validity, inflated κ, tiny samples)**: AdaMAST accepted all three taxonomies (κ 1.00 / 0.91 /
  0.89 on 22 / 15 / 20 errors, single model). GLITCHMAP's per-mode certification on 120 held-out runs kept 3 of 20
  induced modes (+1 signal); on HoVer none, where the per-mode κ lower bounds were 0.07–0.31.
- **W4 (no discrimination check)**: the "truncated output" signal fired on 86–94 % of HotpotQA/HoVer runs, failed or
  not (the outputs are long document lists); the lift test removed it.
- **W8 / G6 (everything vs targeted)**: AdaMAST's enricher attached findings to 181 reflective examples; GLITCHMAP's
  planner injected a targeted plan in 7 of 129 mutations. Both ended within noise of GEPA, i.e. on GLM the extra
  diagnostic text neither helped nor hurt measurably; GLITCHMAP got there for 7× less judge spend.
- **W11 (cost)**: judge $0.22 (AdaMAST) vs $0.03 (GLITCHMAP) over the three optimizations.

## 5. Known limitations of GLITCHMAP

- Certification needs passing *and* failing runs; on tasks where nearly everything fails, lift is undefined and
  modes stay provisional.
- With one model, reading-style diversity is weaker than model diversity; κ is still a self-consistency measure.
- The causal check is per mutation and small-n; θ is updated from point estimates (documented in `causal.success`).
- Contrast needs either gold labels or a correct run on the same input; label-free use falls back to the
  disagreement triage without contrast.
- `prior_fix` (the pseudo-successes a certified mode starts with, default 1) is a prior knob; the fix and plain-reflection posteriors are learned, the prior is not.
- **Online mode is incomplete inside GEPA (found 2026-12-01).** `observe` turns uncovered findings into *candidate*
  modes and retires silent ones, but the GEPA enricher never certifies candidates during a run, so a new mode can
  never drive a mutation; with `judge_only_certified` the candidates are not even judged. Online is therefore off
  in both head-to-head runs (GLM and Luna), like AdaMAST's frozen taxonomy. To do for v2: a bounded, periodic
  re-certification of candidates on the minibatch traces seen so far (held-out half, same κ and lift gates),
  then an online-vs-frozen arm on the same three benchmarks.
