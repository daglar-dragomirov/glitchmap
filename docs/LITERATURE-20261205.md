# Literature check before any novelty claim (2026-12-05)

Done by the main agent with `orx discover` (embedding and keyword, 24 queries; the queries follow
docs/GLITCHMAP-NEXT-FABLE-20261205.md §6.4). Every paper below was opened with `orx paper`. Its title and authors
were read from the paper itself. These are arXiv preprints unless a venue is named. Venue and year still have to be
checked again when the bibliography is written. Links: `https://www.alphaxiv.org/abs/<id>`.

## The closest work, and what it does to GLITCHMAP's claims

| id | paper (authors) | what it shows | consequence for GLITCHMAP |
|---|---|---|---|
| 2611.08285 | *Hard Issue, Weak Model, or Bad Run? Rethinking Failure Prediction for Coding Agents* (Shi, Assunção; NC State) | On SWE-bench Verified, a run-independent issue-difficulty score reaches AUROC 0.92, while trajectory-based failure predictors reach about 0.62. Beyond difficulty and model ability, the trajectory adds about nothing. Per-issue model switching gains nothing on held-out runs. | **The core of N1 / N3 ("history beats trace-based codes") is published for trajectory predictors.** GLITCHMAP extends it to induced failure taxonomies and to prompt optimization, and adds per-code certification. Cite it as the closest precedent; do not claim the difficulty-beats-trace finding as new. |
| 2608.25920 | *Repair or Resample? Rethinking Failure Debugging in LLM Multi-Agent Systems* (Luan, Zhang, Yang, Yu, Chen, Hu) | A full rerun "repairs" 6.9 % of multi-agent failures (pass@3), and reflection or critic repair does no better. 39 of 54 initially successful runs regress at least once in three reruns. A replay framework separates causal repair from stochastic recovery. | **The "re-read noise" idea is published for repair of multi-agent failures.** Still open: the decomposition of a *prompt optimizer's* gain (re-read share of apparent fixes, stabilization share) across tasks. That is D1's contribution, and it should be framed as the optimizer counterpart of this paper. |
| 2607.16387 | *Fantastic Adaptive Taxonomies and How to Use Them* (Cemri, Cojocaru, Pan, Liu, Agarwal, Krentsel, Ramchandran, Gonzalez, Zaharia, Dimakis, Stoica, Tang; UC Berkeley et al.), AdaMAST | Induces taxonomies, gates them on agreement among four LLM annotators, and checks human faithfulness on TRAIL (κ 0.725). On Terminal-Bench, passing trajectories fire a median of 3 codes and failing ones 4. | AdaMAST's own data show codes firing on passing trajectories, which agrees with our pass-fire numbers. It has no per-code outcome certification. That gap is the referee's. |
| 2503.13657 | *Why Do Multi-Agent LLM Systems Fail?* (Cemri, Pan, Yang, Agrawal, Chopra, Tiwari, Keutzer, Parameswaran, Klein, Ramchandran, Zaharia, Gonzalez, Stoica; UC Berkeley), MAST | A fixed taxonomy of 14 failure modes in 3 categories, from annotated multi-agent traces. | The hand taxonomy for node R2's arm (c). |
| 2611.02574 | *RLVR Sharpens the Pencil, Not the Mind* (Bangera, Gupta; MOSS workshop at COLM 2026) | RLVR raises first-try accuracy, while coverage over 256 samples barely moves: "sharpening". | **The stabilization reading is published for RL fine-tuning.** D1's 54–64 % stabilization share (61–71 % before the held-out correction) is the prompt-optimization analogue. Cite it and test the analogy; do not claim the idea. |
| 2610.22466 | *Harness-Delta Attribution: Dissecting Gains from Harness Evolution* (Ding, Lu, Yu, Li, …) | Splits a harness-evolution gain into overfitting (54 %) and test-time scaling (14 %); the rest is an upper bound on what generalizes. | A gain decomposition for harness evolution. It has no re-read null and no split by the seed's per-item rate. D1 complements it. |
| 2610.09239 | *The Winner's Curse in LLM Self-Improvement Loops* (Hu, Tang; Meta, Microsoft) | Keep-if-better loops overstate gains by 13–20 pts at 16 selection items, including in GEPA's and MIPROv2's validation scores. | Selection noise in GEPA is published. GLITCHMAP's `crossfit_leader` and the re-read floor sit inside this line of work. |
| 2611.40858 | *Inflated, Deflated, Model-Specific: What a Worst-Group Gain from Prompt Optimization Measures* (Marchenko, Somov; MIPT, AIRI) | The best-of-36 prompt gain falls below the selection null. Group gains do not replicate across models. | Same family: checks for reading prompt-optimization gains. |
| 2611.22605 | *Simplicity Goes Far: Auditing Prompt Optimizers with Demonstration-Conditioned Prompt Search* (Chen) | A generate-and-select control matches GEPA on GPT-4.1-mini with fewer rollouts. | Mechanism-attribution controls for prompt optimizers. |
| 2610.12601 | *Reflective Prompt Optimization of a Deep-Research Agent* (Lumer, Sen, Subbiah, Paul) | A multi-seed, topic-disjoint GEPA protocol. The validation gap is selection under a noisy judge. | Same family. |
| 2611.39969 | *Agreement With Humans Is Not a Property of the Judge* (Narayanan) | A judge's agreement depends on which human panel it is computed against: 0.43–0.61 with experts, 0.03–0.07 with crowdworkers. | Supports "agreement is not validity", the referee's premise. |
| 2610.35179 | *High Scores, Hidden Failures: Evaluating Codebook-Based LLM Content Analysis* (Senger, Campbell, van der Goot, Plank) | LLM codebook annotation looks good on aggregate metrics but shows run instability and label-level validity failures. | The same argument made for social-science codebooks. Cite it with the referee. |
| 2609.33044 | *Pinned and Still Unstable: Within-Judge Verdict Variance* (Ayyagari; Google) | Pinned, temperature-0 judges still vary between runs on a cloud platform. | Supports test–retest (criterion iii) and the drift check. |
| 2610.29927 | *Your Benchmark Is an Empirical Measure Over Difficulty* (Sun, Yu, Gong, Shen, Zhang, …) | Benchmarks seen as distributions over item difficulty. | Item difficulty as the base measure. Related to the fate tiers. |
| 2611.26897 | *ProbeAgent: Principled Diagnosis of Agent Failures in Verifiable Environments* (Huang, Ma, Lin, Wu, …) | Tests failure hypotheses by changing the task while keeping the suspected cause. | An interventional alternative to taxonomies; related work. |

## What is left that looks new (not found in 24 queries; this is not proof)

1. **Per-code outcome certification of a failure taxonomy**: lift, pass-fire and test–retest, with a power check.
   No paper found certifies taxonomy codes against outcomes. The closest are 2611.08285 (trajectory predictors) and
   2610.35179 (codebook validity).
2. **Noise anatomy of a reflective prompt optimizer's gain**: the share of apparent fixes a re-read also produces,
   and the share of the gain on seed-flaky items, across tasks. The pieces exist elsewhere: stochastic recovery in
   multi-agent repair (2608.25920), sharpening in RLVR (2611.02574), gain attribution in harness evolution
   (2610.22466). This combination, for prompt optimization, was not found.
3. **"Dead" depends on the serving set-up** (ToolHop: 5 of 12 dead rows revived after a provider change). This is
   related to 2609.33044 and to provider-mismatch studies. It is a small point, not a contribution.

## What this changes in the plan

- The paper cannot have "history beats taxonomy" at its centre. That claim belongs to 2611.08285 and is cited as a
  precedent. The centre is the referee (if R1 ends JUDGE-INDEPENDENT) or the noise anatomy (D1), as Fable's §6.2
  already allows.
- D1 (node S1) is worth more after this check: its closest neighbours are in other settings.
- R2 arm (c) uses MAST's 14 modes (2503.13657), paraphrased in experiments/screens/data/mast_taxonomy.json.
