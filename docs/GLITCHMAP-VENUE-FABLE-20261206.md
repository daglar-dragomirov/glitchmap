# GLITCHMAP — venues, the bar, gaps and the revision plan (independent review, 2026-12-06)

Reviewer: Fable 5.2 (author of the two reviews of 2026-12-05; this one builds on them and does not repeat them).
Read-only: no model call, no money, no git operation, no server, no credentials. The only file written is this one.

Marks: **[W url]** a fact read today on the page named; **[P file]** quoted from the repository
(S = `docs/SCREENS.md`, C = `docs/CHAPTER-DRAFT-20261205.md`, T = `docs/paper/main.tex`, N = the "next" review);
**[E]** my estimate or judgment. Anything without a [W] mark about a venue is an estimate.

---

## 0. The answer on one screen

1. **Venue.** Three targets, in calendar order: an **ICLR 2027 workshop** (paper deadline about 1 Feb 2027; the list
   of accepted workshops is due 7 Dec 2026, so the exact workshop is chosen next week), **GEM at ACL 2027** (the only
   confirmed *archival* option that fits; deadline not announced, last year 19 March), and the **ICML 2027 successor of
   "Failure Modes in Agentic AI"** or, failing that, **NeurIPS 2027 "Who Verifies the Agents?"** (both unannounced).
   AAAI-27 and ICSE 2027 workshop deadlines have passed.
2. **Bar.** Workshop acceptance is not the hard part (the ICML 2026 failure-modes workshop lists about 170 accepted
   papers). The draft is above the typical workshop paper on controls and statistics and below it on three visible
   axes: one task model, no human check, no released data.
3. **Biggest gap, new in this review.** The paper never measures whether the outcome is *legible from the trace at
   all*. If a score-blind judge asked directly "did this run fail?" also sits near AUC 0.55 on HotpotQA and HoVer, then
   "agreement is not validity" is really "failure is not visible in the trace", and no taxonomy could pass. One
   $2 node decides which paper this is. It is the first experiment to run.
4. **Recommendation: extend-then-submit.** Four paid nodes, about **$10–13** in total, plus $0 analyses, about three
   weeks. No pivot. No frontier judge on more tasks. The library is at its ceiling as a method and should be frozen
   after two small additions (a referee card and a gain card).
5. **Honest caveat on the goal.** CORE ranks conferences, not workshops. Most ML workshops are non-archival, so a
   paper there is a presentation, not a publication. If the owner needs a countable publication, GEM (ACL Anthology)
   is the one to aim at.

---

## 1. Venues

### 1.1 CORE ranks (checked today on portal.core.edu.au, source ICORE2026)

| conference | rank | | conference | rank |
|---|---|---|---|---|
| NeurIPS | A* | | KDD | A* |
| ICML | A* | | WWW, SIGIR, ICSE, FSE, CHI, COLT | A* |
| ICLR | A* | | NAACL, EACL | **A** (not A*) |
| ACL | A* | | AAMAS, UAI, AISTATS | **A** |
| EMNLP | A* | | COLING | B |
| AAAI | A* | | COLM | not listed |
| IJCAI | A* | | | |

[W https://portal.core.edu.au/conf-ranks/?search=NeurIPS&by=acronym&source=all — same query per acronym.]
CORE ranks the conference only; a workshop inherits nothing formally. NAACL 2027 and EACL 2027 workshops are out
by the owner's rule.

### 1.2 Workshops, deadlines from now to September 2027

| # | workshop | parent (dates, place) | paper deadline | length | archival | dual submission | fit | URL |
|---|---|---|---|---|---|---|---|---|
| 1 | **ICLR 2027 workshops** (list not yet public; decisions to organisers 7 Dec 2026) | ICLR 2027, 26–30 Apr 2027, San Francisco; workshops on days 4–5 | suggested **1 Feb 2027**; notification 26 Feb 2027 | set per workshop; ICLR encourages a short-paper track | per workshop, usually non-archival | per workshop | 3–5, depends on the list | https://iclr.cc/Conferences/2027/CallForWorkshops , https://iclr.cc/Conferences/2027/WorkshopGuidelines |
| 1a | SEA: Scaling Environments for Agents (2nd ed.) — the only ICLR 2027 workshop site found so far | ICLR 2027, 29 or 30 Apr | 1 Feb 2027 (tentative) | short 4 pp, long 9 pp | non-archival | not stated; not for already-published work | 2 | https://sea-workshop.github.io/2027/ |
| 2 | **GEM**, 6th Workshop on Generation, Evaluation and Metrics | ACL 2027, Kyoto; workshops 18–19 Aug 2027 | **not announced**; 2026: direct 19 Mar, ARR commitment 9 Apr. ACL 2027 workshop notifications are due 22 May 2027 | not on the 2026 page (ACL style) | **archival** (ACL Anthology) or non-archival abstract | non-archival abstracts allowed for work under review elsewhere | **4** | list: https://2027.aclweb.org/program/workshops/ ; 2026 CFP: https://www.aclweb.org/portal/content/fifth-generation-evaluation-metrics-workshop |
| 3 | Successor of **Failure Modes in Agentic AI** (FAGEN) | ICML 2027, Rio de Janeiro, 31 Jul–6 Aug 2027 | **not announced**; 2026: 11 May, notification 25 May | 8 pp, ICML style | non-archival | allowed | **5** if it runs again | 2026: https://fagen-workshop.github.io/ ; ICML 2027 call: https://icml.cc/Conferences/2027/CallForWorkshops ("will be posted here soon") |
| 4 | Successor of **Who Verifies the Agents? Toward Reliable Agent Development** | NeurIPS 2027 (2026 ed.: 12 Dec 2026, Sydney) | **not announced**; NeurIPS 2026 workshops used about 29 Aug | not found | not found | not found | **5** | https://neurips.cc/virtual/2026/workshop/137488 |
| 5 | Successor of **Can We Trust AI Evaluation?** (TAE) | NeurIPS 2027 (2026 ed.: 12 Dec 2026) | not announced; 2026: 29 Aug, notification 22 Sep | 8 pp, NeurIPS style | non-archival | not stated | 4 | https://tai-eval.github.io/cfp/ |
| 6 | Successor of **Evaluation and Trustworthiness of Agentic AI** | KDD 2027, San Jose, 1–5 Aug 2027 (dates from aggregators, not the official page) | not announced; 2026: 1 Jun, extended to 10 Jun | 9 pp, ACM style | non-archival | not stated | 4 | https://kdd-eval-workshop.github.io/agenticai-evaluation-kdd2026/ |
| 7 | **Insights from Negative Results in NLP** (7th in 2026) | EMNLP 2027 (place and dates tentative: Mexico or Central America, early Nov) | not announced; 2026: 8 Jun direct, 25 Jun ARR | **4 pp** short | proceedings (archival) | **not allowed** while under review elsewhere | 4 for the referee half | https://insights-workshop.github.io/2026/cfp |
| 8 | REALM, Research on Agent Language Models (2nd in 2026) | EMNLP 2027 | not announced; 2026: 5 Aug direct | not on the page | not on the page | not on the page | 3 | https://realm-workshop.github.io/ |
| 9 | ICML 2026 neighbours that may return: Statistical Frameworks for Uncertainty in Agentic Systems; Hypothesis Testing Workshop; Combining Theory and Benchmarks | ICML 2027 | not announced | — | — | — | 3–4 | https://icml.cc/virtual/2026/events/workshop |
| 10 | IJCAI 2027 workshops | IJCAI 2027, Kyoto, 7–13 Aug 2027 | not announced | — | — | — | unknown | https://www.ijcai.org/future_conferences |
| — | AAAI-27 workshops (Montreal, 22–23 Feb 2027) | AAAI-27 | **passed** (20 Nov 2026) | — | — | — | — | https://aaai.org/conference/aaai/aaai-27/workshop-program/ |
| — | ICSE 2027 workshops (Dublin) | ICSE 2027 | **passed** (13 Nov 2026) | — | — | — | — | https://conf.researchr.org/track/icse-2027/icse-2027-workshops |

Notes on the table:
- **ICLR 2027.** The call page gives the workshop days as "29 and 30 April 2026", an obvious typo for 2027; the main
  page gives 26–30 April 2027. ICLR 2026 workshops that fit and may return: *I Can't Believe It's Not Better: Where LLMs
  Need to Improve* (negative results; 2026 deadline 31 Jan, short papers 4 pp, optional archival), *Agentic AI in the
  Wild: From Hallucinations to Reliable Autonomy*, *AI with Recursive Self-Improvement*, *Lifelong Agents*
  [W https://iclr.cc/virtual/2026/events/workshop , https://sites.google.com/view/icbinb-2026 via search]. None is
  confirmed for 2027. Check https://iclr.cc/virtual/2027/events/workshop from 8 Dec.
- **ACL 2027 workshop days.** The conference site says 18–19 Aug [W https://2027.aclweb.org/]; the older joint call
  says 21–22 Aug [W https://www.aclweb.org/portal/content/joint-call-workshops-proposals-2027]. The conference site is
  newer.
- **EvalEval** (Workshop on Evaluating Evaluations) ran at ACL 2026 with proceedings in the Anthology
  [W https://aclanthology.org/events/evaleval-2026/] and is **not** on the ACL 2027 list. Its 2027 home is unknown; if
  it lands at EACL or NAACL it is outside the owner's rule.
- **"Who Verifies the Agents?"** has Mert Cemri and Melissa Pan among its organisers [W the NeurIPS page], the
  authors of MAST and AdaMAST. That is the best-informed audience this paper can get and the most demanding one.
  The tone of §4 of the paper has to survive being read by them (see §3, gap 3).

### 1.3 Top three and why

| rank | venue | why | risk |
|---|---|---|---|
| 1 | **ICLR 2027 workshop**, 1 Feb 2027 | Nearest date; eight weeks is enough for the must-have nodes; non-archival, so it does not block an archival version later; reviews arrive by 26 Feb, in time to improve the GEM version | the fitting workshop may not exist this year; then send the anatomy half to the closest agent workshop as a short paper, or skip to GEM |
| 2 | **GEM at ACL 2027**, about late Mar–Apr 2027 | The only confirmed, fitting, **archival** venue at an A* conference; its CFP names "LM as judge" and the link between metrics and outcomes; the draft is already in ACL style; a ReproNLP and an opinion track exist | deadline unknown; it lands close to other ARR work; needs the human check (§4, E6) to look native to an NLP audience |
| 3 | **ICML 2027 failure-modes workshop** (about May) or **NeurIPS 2027 "Who Verifies the Agents?"** (about Aug) | Exact topical fit: failure taxonomies, trace diagnostics, verified fixes, careful negative results are in scope by the 2026 CFP | neither is announced; both non-archival |

**Timeline.**

| when | what |
|---|---|
| 7–15 Dec 2026 | read the ICLR 2027 workshop list and CFPs; pick the target; do the $0 analyses of §6.3 |
| 15 Dec – 10 Jan | paid nodes E1–E4 (§4), about $10–13 |
| 10–28 Jan | rewrite to the target's template; internal review |
| **1 Feb 2027** | ICLR workshop submission (date to be confirmed per workshop) |
| 26 Feb | ICLR workshop decisions |
| Mar – Apr | GEM archival version: add reviews' points and the human check; watch https://gem-workshop.com/ for the date |
| May – Jun | ICML / KDD workshop, only if the GEM version is not jeopardised (non-archival only) |
| Aug – Sep | NeurIPS 2027 workshop as the fallback |

MORPHEN's ARR deadline is 4 Jan 2027 [P N §6.1]; the paid nodes here are evaluations of saved programs and saved
traces and do not compete for the same runs.

---

## 2. The bar at these workshops

What I could open. Counts of models, tasks and so on are from abstracts; where an abstract is silent I say so rather
than guess. I found no award lists for any of these workshops.

| workshop | paper (opened) | scale | human validation | stats in abstract | code/data |
|---|---|---|---|---|---|
| GEM 2026 @ ACL (76 papers in the volume; archival, 10–13 pp with references) | *An Empirical Study of LLM-as-a-Judge: How Design Choices Impact Evaluation Reliability* — https://aclanthology.org/2026.gem-main.19/ | 2 datasets (BIGGENBench, EvalBiasBench); models not stated | alignment with existing human judgments | none named | not stated |
| GEM 2026 | *Near-Miss: Latent Policy Failure Detection in Agentic Workflows* — https://aclanthology.org/2026.gem-main.30/ | 1 benchmark (τ²-verified Airlines), "several" LLMs | not stated | rates only (8–17 %) | not stated |
| GEM 2026 | *Stability vs. Manipulability: Evaluating Robustness Under Post-Decision Interaction in LLM Judges* — https://aclanthology.org/2026.gem-main.57/ | 2 benchmarks (MT-Bench, AlpacaEval); a new metric | none | none named | not stated |
| EvalEval 2026 @ ACL (21 papers) | *When Scanners Lie: Evaluator Instability in LLM Red-Teaming* — https://aclanthology.org/2026.evaleval-1.11/ | 1 tool, 25 attack categories | none ("without extensive manual annotation") | accuracy 72 → 89 %, spread ± 33 % | not stated |
| FAGEN @ ICML 2026 (about 170 accepted; non-archival, 8 pp) | *AgentLens: Revealing The Lucky Pass Problem in SWE-Agent Evaluation* — https://arxiv.org/abs/2605.12925 | 2,614 trajectories, 8 model backends, 60 SWE-bench Verified tasks | not stated | rates per model | code and benchmark released |
| FAGEN @ ICML 2026 | *Where LLM Agents Fail and How They Can Learn From Failures* (AgentDebug) — https://arxiv.org/abs/2509.25370 | 3 environments; taxonomy + annotated benchmark + method | trajectories "systematically annotated" | gains vs baseline | promised |
| FAGEN @ ICML 2026 | *Towards a Science of AI Agent Reliability* — https://arxiv.org/abs/2602.16666 (also ICML 2026 main track) | 15 models, 2 benchmarks, 12 metrics | — | — | dashboard |
| KDD 2026 eval workshop (47 accepted; 9 pp) | list only: https://kdd-eval-workshop.github.io/agenticai-evaluation-kdd2026/ | — | — | — | — |

Reading of the bar [E]:
- **Acceptance.** These workshops accept broadly (about 170, 76 and 47 papers). A careful empirical paper with one
  clear finding gets in. The draft, repaired for readability, is very likely above the acceptance line at any of
  them: about 85 % at an ICML/NeurIPS/KDD agent workshop, about 65–70 % at GEM archival.
- **Oral or highlight.** The papers that stand out at the agent workshops are dual-submitted main-conference work with
  8–15 models and released benchmarks. The draft is not there and cannot get there on $39.
- **Typical workshop paper**: 1–3 datasets, several models, a new metric or audit, descriptive rates, little
  inferential statistics, human validation rare, code often absent from the abstract.
- **Where the draft is stronger than typical**: pre-registered decision rules with simulated operating
  characteristics, a positive control, bootstrap intervals, a public-corpus check, a self-correction (regression to
  the mean), a tested library.
- **Where it is weaker than typical**: one task model; no human look at a single code; no data release; and it is
  much harder to read than any of the papers above.

---

## 3. Gap analysis of the draft, ranked by effect on acceptance

1. **Missing alternative explanation: outcome legibility.** §4's "Reading" says the deficit "lies mostly in what the
   taxonomy is accepted on, not in judge strength" [P T 154–157]. The data do not separate that from "on exact-match
   QA, failure cannot be seen in the trace without the gold answer". R2 already hints at it: even a *score-aware* GLM
   judge certifies nothing on HotpotQA and HoVer [P S 1139–1140]. The paper needs the ceiling: the AUC of a score-blind
   judge asked the direct question "did this run fail?" on the same traces. Without it the strongest reviewer
   objection is unanswered. Fix: E1 (§4).
2. **Two papers in five pages.** The referee and the anatomy share one idea (item history) and nothing else: different
   data, different tasks, different related work. A reader gets nine numbers in the abstract and undefined terms
   ("re-read", "seed", "A0/A1/A2", "history class", "a vote over agent forms"). At 8–9 pages keep one paper with a
   stated bridge; at 4 pages (ICBINB-style, Insights) **split**: A = referee, B = anatomy.
3. **The construct claim is exposed.** MAST and AdaMAST never claimed their codes are failure *detectors*; a code like
   "step repetition" names a behaviour that may occur in a passing run, as the D6 note itself concedes [P S 1474–1476].
   The paper must say precisely which use it tests: codes *as optimizer feedback or as failure statistics*. And the
   sentence "codes should be certified … before they serve as optimizer feedback" [P T 156] has no experiment behind
   it; this project's own consumer experiments were negative [P N §5 "Drop"]. Say "before they are read as failure
   rates", or show evidence.
4. **One task model.** Title and abstract speak about failure taxonomies and prompt optimizers in general; every trace
   and every optimized program comes from GLM 5.3 Flash. Fix: E2 for the referee half; for the anatomy say "one task
   model" in the abstract.
5. **The headline zero depends on thresholds and on power.** "No code is certified" under pass-fire ≤ 5 %, κ lower
   bound ≥ 0.6, ≥ 8 fires. At IFBench's 44 failures a real code with κ 0.74 passes only 57 % of the time [P S 1126].
   Near-misses exist (IFBench A.3, ToolHop A.6, Luna's C.8 one trace away [P S 1239, 1318]). Show a sensitivity table
   (certified codes as pass-fire goes 5 → 10 → 15 % and the κ bound 0.6 → 0.4) and the power per task. $0.
6. **The positive control looks circular.** A judge that sees the metric's verdict tracks the verdict. It proves the
   referee *can* say yes; a reviewer will call it leakage. Add the non-leaking half: deterministic signatures
   selected on half A and certified on half B only [P S 1146–1147 says they are in-sample for half A]. $0.
7. **"Three judge strengths" overstates.** The Sonnet taxonomy failed AdaMAST's own gate (κ 0.52), so it is not an
   agreement-accepted taxonomy; HotpotQA's Luna taxonomy was `review_required` too. Keep Sonnet as a boxed side
   result, out of the headline sentence.
8. **MAD is in the abstract as support; by the paper's own rule it is UNINFORMATIVE** (25 failures, codes rarely
   fire). Move it out of the abstract or state the verdict there. Also the counts flip order: Table 1 is fail/pass,
   the MAD sentence is pass/fail ("133/25") [P T 112, 145].
9. **"History does better" is still oversold.** My previous review showed that history predicts a plain re-read as
   well as the optimized program and that an oracle failure detector loses the ε² comparison [P N §0.2–0.3]. The
   draft keeps "AUC 0.98 … against 0.46" with no base-rate or difficulty baseline. Cut it to two sentences framed as
   the difficulty baseline, or add the trivial baseline row.
10. **Anatomy: the number in the abstract is the weak one.** "About half" is 44.9 % [11, 73]; the interval allows
    almost anything. The robust number is the re-read share, 72.9 % [64.8, 81.7]. Lead with it. But define it
    properly: LiveCodeBench's value is 1.14 [P S 1260], so it is a ratio of rates, not a share, and it needs its A/A
    reference value (what a program equal to the seed gives) next to it.
11. **Anatomy: the seed that was re-read is not the system that was optimized.** Saved runs used other providers;
    ToolHop's seed moved +26 pp and BFCL's −12 pp [P S 1257, 1263]. ToolHop is also the task that carries the
    "never-solved" gain. The limitation is stated; the consequence (ToolHop may be a serving artefact) is not.
    Report the pooled anatomy with and without the two drift-flagged tasks.
12. **In-sample rows.** Best programs were selected on the rows re-read. Stated honestly, but it leaves the paper
    without one out-of-sample number. Fix: E3.
13. **The recommended control is not run.** The paper tells others to add a cost-matched self-consistency control
    [P T 198] and does not show one. The seed's six reads are already paid for: a majority vote of k seed reads
    against the best program is a $0 table (§6.3).
14. **Statistics presentation.** Table 1 has no intervals; the bootstrap unit (rows within task, or tasks) is not
    stated; certification over 9–28 codes per task has no word on multiplicity (it is conservative, say so); two
    judge reads only.
15. **One table, one figure.** The paper's natural signature figure is missing: every code of every arm as a point,
    fire rate on passes (x) against fire rate on failures (y), with the certification region shaded. It shows the
    result in one look and makes the thresholds visible.
16. **Reproducibility.** No anonymised repository link, no data release (traces, judgments, reads), no exact model
    identifiers, dates and providers, no judge prompt. Workshops on evaluation notice this.
17. **Project-diary voice.** "Two earlier rules in the project failed this check after they had cost money"; "Our
    first reports used this estimator". Rewrite as method: pre-registered rules with simulated operating
    characteristics; an estimator and its bias.
18. **Related work is thin on the classics a measurement audience expects**: construct validity and measurement
    theory for ML evaluation, error bars for evals, self-consistency, item response theory / dataset cartography,
    TRAIL, Who&When. I assert none of these citations; each has to be opened with `orx paper` by the main agent.
19. **Anonymity.** "A vote over agent forms" is unpublished own work with no citation; a reviewer cannot evaluate it.
    Drop it from the workshop paper or describe it in two sentences as an anonymous selection baseline.

---

## 4. Experiments

Costs are scaled from the ledger lines in SCREENS: Luna judge call $0.0007–0.0013; R1 = 3,600 Luna calls + 2
generations = $3.92, 43 min; S1 = about 6,000 GLM task calls = $4.08, 79 min; QA base harvest 1,261 calls = $0.071;
Luna AdaMAST generation $0.13–0.20 per task; Sonnet judge call $0.027 and generation $6.90 [P S 1181, 1219, 1249,
1370; N §5]. Every node keeps the project's rule: decision rule and its simulated power before any money.

### Must-have

| id | question | design | decision rule (sketch) | cost, time | what it changes |
|---|---|---|---|---|---|
| **E1** | Is failure legible from the trace at all? | Same 897 traces (5 tasks). Score-blind Luna judge, one question: "Did this run reach a correct final result? Probability 0–100." Two reads. No taxonomy. | Per task: legibility AUC with interval. **LEGIBLE** iff AUC lower bound ≥ 0.70. Then compare with the best any-code AUC of Table 1. If legible and the taxonomy is far below: the taxonomy is the problem (the paper's claim stands, stronger). If not legible: the claim for that task becomes "no trace-only code can be valid here", and the title question changes per task. | ≈ 1,800 calls ≈ **$2**, 30 min | Resolves gap 1. Adds a "legibility ceiling" column to Table 1. Either outcome is publishable and both make the paper more honest. |
| **E2** | Does the referee result hold for a second task-model family? | Fresh base-program rollouts with `deepseek/deepseek-v4-flash-0731` (already priced and approved in the sister project) on HotpotQA, HoVer, IFBench, 200 each. Stock Luna AdaMAST generation + Luna judge, two reads (arm A2 only). | R1's rule on three tasks: JUDGE-INDEPENDENT iff pooled pass-fire ≥ 15 % (lower bound ≥ 10 %) and no code certified on ≥ 2 tasks. Simulate at three tasks first. | harvest ≈ $0.3 + 3 generations ≈ $0.6 + 1,200 calls ≈ $1.4 → **≈ $2.5**, 1 h | Removes "one task model" from the referee half. |
| **E3** | Where does the gain sit on rows the optimizer never selected on? | S1 on fresh rows: for the 8 tasks, the same saved seed and best programs on rows outside the selection set (DEV, never TEST), seed × 6, best × 2, held-out bins from the start. Same provider for both arms. | S1's rule with the held-out estimator, fixed before the run. Report the out-of-sample net gain beside the in-sample one (winner's curse, measured directly). | ≈ 500 rows × 10 reads ≈ **$4**, 80 min | Gives the anatomy an out-of-sample number; tightens [11, 73] by pooling with S1; turns the winner's-curse paragraph from anecdote into a measured shrinkage. |
| **E4** | Is the anatomy about GEPA or about prompt optimizers? | The saved seed-0 MIPROv2 and SIMBA programs on the 8 tasks exist [P S 1297]. Re-read each best × 2 on S1's 490 rows; the seed's six reads are reused. | Report-only per optimizer; pooled re-read share and held-out split with intervals. | ≈ 2,000 calls ≈ **$1.5–3**, 40 min | Lets the title say "prompt optimizers". Without it, say "GEPA". |

Must-have total: **≈ $10–12**. If the budget must be cut, the order is E1, E3, E2, E4.

### $0, also must-have (analysis of saved data)

- Threshold sensitivity and per-task power table (gap 5).
- Held-out-half positive control for the deterministic signatures (gap 6).
- Self-consistency rows from S1's reads: majority of 3 and of 5 seed reads against one read of the best program, with
  the token cost of each (gap 13).
- Re-read share: A/A reference value and a definition that cannot exceed 1, or a renamed ratio (gap 10).
- Anatomy with and without drift-flagged tasks (gap 11).
- The per-code scatter figure (gap 15).

### Nice-to-have

| id | question | design | cost | verdict |
|---|---|---|---|---|
| **E5** | Is it AdaMAST only? | MAST's 14 modes, score-blind GLM or Luna judge, two reads, on the 600 QA traces (R2 ran MAST score-aware only). | ≈ $0.6–1.5 | Do it if E1 and E2 leave budget; one more column in Table 1. |
| **E6** | When a code fires on a passing run, is the behaviour really there? | The owner and one more person label 60 (trace, code) pairs sampled from pass-fires of Luna's A2 arm: "behaviour present / absent". | $0, about 4 hours of human time | Strongly recommended for GEM. It separates "the judge hallucinates" from "the code describes behaviour, not failure", which is the paper's actual thesis. |
| **E7** | Tool tasks at adequate n | R5 of the previous review. | $2–3 | Only for a venue above a workshop. |
| **E8** | A public corpus with human labels | TRAIL through the referee, if outcomes can be recovered. The main agent must first verify the data and licence. | $0 | Try for half a day; MAD alone is weak support. |

### Rejected

| idea | reason |
|---|---|
| Frontier judge on more tasks (Sonnet on HotpotQA, or Opus) | $7–20 per task; R6 already cost $18 for a MIXED. E1 answers the underlying question for $2. State the limit instead. |
| A second seed for every configuration | The owner dislikes re-runs, and the judged traces are fixed; judge re-reads already measure that noise. D1 has six optimizer runs per QA task. |
| New GEPA runs with a second task model for the anatomy | $4–14 per run [P S 683, 816]; does not fit. Scope the anatomy claim to one task model. |
| PUPA repair | $0.3 for one more row in a table; no reviewer will ask. |
| Beating AdaMAST downstream | Unchanged from both earlier reviews. |

---

## 5. GLITCHMAP itself: ceiling or room?

**As a method that raises scores: at its ceiling, unchanged** [P N §4]. Do not reopen it.

**As a measurement layer: two small additions, then freeze the library.**

| idea | what it is | cost | my view |
|---|---|---|---|
| **Referee card** | A one-box reporting standard beside any taxonomy's agreement κ: per code n fires on failures / passes, lift with interval, pass-fire, retest κ, power at this n, and the task's legibility ceiling (E1). `RefereeReport` already holds all but the last. | $0 | **Do it.** It is the paper's practical contribution and fits in a figure. |
| **Gain card** | The same for any "X improves Y" claim: net gain, re-read ratio with its A/A reference, held-out split by seed pass rate, k-vote self-consistency row. | $0 | **Do it.** A pull request to an optimizer library carries this further than a paper does. |
| **Legibility ceiling** | E1 as a library function: before inducing any taxonomy, ask whether failure is visible in the trace. | inside E1 | **Do it.** This is the new idea of this review and the cheapest way to make the referee constructive rather than only negative. |
| **Open outcome matrices** | Release traces × codes × judge reads × outcomes × re-reads for the 5 + 8 tasks. | $0 | Do it with the paper. Call it a data release, not a benchmark. |
| **Regression to the mean as its own short note** | Any paper that bins items by a noisy measurement and then reports per-bin gains has this bias ("fixed / broke" tables, "hard items improved most"). Simulation plus this project's 67 → 45 % plus one public per-item result set. | $0 | The unexpected angle I would take seriously. General, citable, fits a hypothesis-testing or evaluation-science workshop as a 4-page paper. It is paper B's core if the draft is split. |
| Outcome-gated induction (taxonomy repair loop) | Replace AdaMAST's agreement gate with the referee: induce on pass-vs-fail contrast, apply score-blind, keep codes certified on held-out traces. | $5–10, 2–3 weeks | **Only after E1.** If E1 says failure is not legible on a task, no induction can pass there and the loop is pointless. If E1 says legible on ≥ 2 tasks, this is the one route to a constructive result. P(a certified frequent code on ≥ 2 tasks) ≈ 30 % [E]. |
| Referee for LLM-judge rubric items | The same test for rubric criteria against human preference labels on public judge benchmarks. | $0–3 | A good follow-up for a GEM audience; not for this paper. |
| History-based routing; referee as a training signal | — | — | No. The first was measured against (a vote of the seed gains under 1 pp [P N §5 "Drop"]); the second has no evidence at all. |

**Recommendation: extend-then-submit.**

| path | budget | time | outcome [E] |
|---|---|---|---|
| polish-and-submit | $0 | 1 week | accepted at a non-archival agent workshop ≈ 70 %; at GEM archival ≈ 45 %; gap 1 stays open and a MAST author will find it |
| **extend-then-submit (recommended)** | **$10–13**, hard cap $15; inside the $39 on the key | 3 weeks | ≈ 85 % non-archival, ≈ 65–70 % GEM archival; the claim becomes one a critic cannot redirect |
| extend + outcome-gated induction | $20–25 (needs the owner's approval) | 5–6 weeks | a Findings-level paper if it works (≈ 30 %); otherwise the same workshop paper, later |
| pivot | — | — | not justified: both legs hold |

---

## 6. Revision plan for `docs/paper/main.tex`

### 6.1 Section by section

| section | edit |
|---|---|
| **Title** | Keep the first half. Second half only if the paper stays joint and E4 ran: "…and What a Prompt Optimizer's Gain Is Made Of"; else "…a Reflective Optimizer's Gain". For a split: A "Agreement Is Not Validity: Certifying Failure Taxonomies Against Outcomes"; B "Most Apparent Fixes Are Re-reads: A Gain Anatomy for Prompt Optimization". |
| **Abstract** | At most four numbers: pooled pass-fire, legibility ceiling against any-code AUC (E1), re-read share, out-of-sample gain against in-sample (E3). Remove MAD, the history AUC, the 67 → 45 % correction (it goes to §5) and the Sonnet clause. Name the scope: "one task model family" or two after E2. |
| **§1 Introduction** | Open with one concrete trace: a passing HoVer run on which three codes fire. State the use being tested (codes as failure statistics and as optimizer feedback), and that taxonomy authors do not claim detection (gap 3). Three contributions: referee with operating characteristics; evidence with a legibility ceiling; gain anatomy with an unbiased estimator. |
| **§2 Related work** | Keep; add one paragraph on measurement validity and evaluation statistics (citations to be verified with `orx paper`). Move "we do not claim it as new" next to the history result. |
| **§3 Referee** | Add a definition box (the referee card). Rewrite "Rule power before money" as "Pre-registered rules and their operating characteristics" without the project history. Positive control: lead with held-out deterministic signatures, then the score-aware judge, named as an upper bound, not as a fair competitor. Add the power table. |
| **§4 Validity** | New Table 1: per task, pass-fire and any-code AUC for A0 / A1 / A2 with intervals, **plus the legibility ceiling (E1)** and the second task model (E2). New Figure 1: per-code scatter with the certification region. Threshold-sensitivity table in the appendix, one sentence in the text. Sonnet: a short paragraph that says first that the taxonomy missed the gate. MAD: state UNINFORMATIVE in the first sentence; fix the pass/fail order. History: two sentences, as the difficulty baseline, with the trivial baseline. Rewrite "Reading" according to E1's outcome. |
| **§5 Anatomy** | Define seed, read, re-read once, in a sentence each. Lead with the re-read ratio and its A/A reference. Then the held-out split, with the estimator's bias shown on the A/A simulation in one small panel. Add: E3 (out-of-sample), E4 (MIPROv2, SIMBA), the self-consistency rows, the with/without-drift rows. Drop the "vote over agent forms" row or anonymise it in two sentences. |
| **§6 Conclusion** | Two recommendations only: report a referee card beside κ; report a gain card beside a gain. |
| **Limitations** | Keep. Add: codes as descriptions against codes as detectors; serving drift as a threat to ToolHop specifically; no human check (or E6's result). |
| **Appendix** (new) | Per-code tables for every arm; judge prompt; model identifiers, providers, dates; rule simulations; cost table; data and code statement with an anonymised link. |

### 6.2 New figures and tables

1. **Fig. 1** — per-code scatter: fire rate on passes against fire rate on failures, all arms, certification region shaded, the certified positive-control codes marked.
2. **Fig. 2** — the present anatomy bar chart, with interval whiskers on the pooled rows and drift-flagged tasks marked; a small inset with the A/A bias of the old and the held-out estimator.
3. **Table 1** — validity by task: n fail / pass, pass-fire and AUC per arm with intervals, legibility ceiling, second task model.
4. **Table 2** — positive control and power per task.
5. **Table 3** — anatomy per task and pooled: net gain in-sample and out-of-sample, re-read ratio with A/A reference, held-out flaky share, k-vote self-consistency.
6. **Box** — the referee card (and the gain card, if space).
7. **Appendix tables** — threshold sensitivity; per-code detail; costs.

### 6.3 Ordered to-do list (approve item by item)

| # | item | cost | needs approval |
|---|---|---|---|
| 1 | Read the ICLR 2027 workshop list (from 7–8 Dec); choose the target and its template; decide joint or split | $0 | yes: venue |
| 2 | $0 analyses: threshold sensitivity + power table; held-out positive control; self-consistency rows; re-read ratio A/A reference; with/without drift; fix pass/fail order | $0 | no |
| 3 | Per-code scatter figure | $0 | no |
| 4 | **E1** legibility ceiling (rule and simulation first) | ≈ $2 | yes |
| 5 | **E3** S1 on fresh rows | ≈ $4 | yes |
| 6 | **E2** second task model for the referee | ≈ $2.5 | yes |
| 7 | **E4** MIPROv2 / SIMBA anatomy | ≈ $1.5–3 | yes |
| 8 | Rewrite abstract, §1, §4 "Reading", §5 per §6.1 | $0 | no |
| 9 | Referee card and gain card in the library; anonymised repository; data release | $0 | yes: release |
| 10 | Literature additions, each opened with `orx paper` by the main agent | $0 | no |
| 11 | Submit to the ICLR 2027 workshop (about 1 Feb) | $0 | yes |
| 12 | E6 human check (60 pairs, two people) and E5 (MAST score-blind) for the GEM version | $0 + ≈ $1 | yes |
| 13 | Submit the archival version to GEM @ ACL 2027 when its date is posted | $0 | yes |
| 14 | Only if E1 says "legible" on ≥ 2 tasks: plan outcome-gated induction as a separate node | $5–10 | yes |

---

## 7. Limits of this review

- **Venue facts are today's.** Six of the ten rows in §1.2 are last year's dates for workshops not yet announced for
  2027; any of them may not run again. The ICLR 2027 list was not public when I searched.
- **OpenReview pages did not load** (browser check), so acceptance rates, reviews and award lists were not seen. The
  bar in §2 rests on abstracts of eight papers, not on full texts.
- **I did not re-derive numbers** this time; they are quoted from SCREENS, the chapter draft and `main.tex`, which
  agree with each other on every figure I compared.
- **Cost estimates** are scaled from ledger lines and can be off by a factor of 1.5, as R6's judge-call estimate was
  [P S 1370]. Each node needs its own smoke.
- **Probabilities in §2 and §5 are judgments**, not measurements.
- **No citation in §3 gap 18 is verified**; I named areas, not papers.
