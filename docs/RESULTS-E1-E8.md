# GLITCHMAP — consolidated results after Round E (E1–E8), 2026-12-07

Every number is quoted from a run's result block or a $0 script's log in `docs/SCREENS.md`; the section named in the
last column holds the full record. Verdicts are by rules fixed and simulated before outcomes.

## 1. The evidence, one row per test

| # | question | data | verdict | headline number | cost | SCREENS.md |
|---|---|---|---|---|---|---|
| R1 | do agreement-accepted codes track outcomes? | GLM, 5 tasks, AdaMAST; judges GLM / Luna | JUDGE-INDEPENDENT | 0 codes certified; pass-fire 44–62 % pooled | $3.92 | R1 — result |
| R2 | can the referee say yes? (positive control) | same traces, judge sees the score | CALIBRATED 3/3 | A.9 34/0, lift +0.79, κ 0.85 | $0.58 | R2 — result |
| R6 | frontier-family judge | IFBench, Sonnet 5.5 | MIXED | 1 narrow code (7/1); pass-fire 33.5 % | $15.14 | R6 — result |
| D6 | public corpus, answer-level failures | MAST-Data AG2 MMLU / GSM-Plus | UNINFORMATIVE | AUC 0.54; pass-fire 11 % / 40.5 % | $0 | D6 — result |
| **E1** | is failure legible from the trace at all? | R1's 897 traces, Luna asked p(correct) | MIXED | legibility AUC 0.55–0.75; taxonomy at the ceiling on 3/5 | $0.97 | E1 — result |
| **E2** | second task-model family | DeepSeek V4 Flash, 3 tasks | JUDGE-INDEPENDENT | pass-fire 52.8 % [LB 47.5]; 0/3 certified | $2.17 | E2 — result |
| **E5** | hand-made taxonomy instead of induced | MAST's 14 modes, score-blind, 5 tasks | NOT ADAMAST-ONLY | pass-fire 46.2 % (Luna), 64.3 % (GLM); 0 certified | $2.02 | E5 — result |
| **E8** | human expert labels | TRAIL GAIA, 103 traces | HUMAN-DIAGNOSTIC (thin) | experts mark errors on 94 % of passes; 1/23 certified at 17 passes | $0 | E8 — result |
| **E8b** | the taxonomy's own annotator, process-visible failures | MAST-Data Magentic-One GAIA, 177 traces | MAST-DIAGNOSTIC (fragile) | AUC 0.81; pass-fire 50 %; 1/14 certified, lost on dedup | $0 | E8b — result |
| **E8c** | E8b's rule on a second MAST system | MAST-Data AG2 OlympiadBench GPT-4o, 187 traces | MAST-DIAGNOSTIC (4 rare modes); 1.4 UNTESTABLE | AUC 0.76; pass-fire 51 %; 4/14 certified, 2–4 pass fires each | $0 | E8c — result |
| **E6** | is the coded behaviour really there on passes? | 80 blinded pairs from R1 A2, two human labellers | BOTH (both labellers) | present on 61.7 % / 60.0 % of passes, 90 % of failures; κ 0.89 [0.77, 0.97] | $0 | E6 — result |
| N3 | history vs taxonomy for predicting fixes | ToolHop / BFCL | HOLDS | AUC 0.84 vs 0.49 | $1.09 | N3 — result |
| **E7** | the same at adequate n | 104 rows, 5 tasks | HOLDS AT N | AUC 0.829 vs 0.481; diff +0.348 [+0.217, +0.466]; no-dead 0.693 | $1.22 | E7 — result |
| S1 | gain anatomy, GEPA | 8 tasks, 490 rows | GENERAL | re-read share 72.9 %; flaky share 44.9 % | $4.08 | S1 — result |
| **E3** | the anatomy out of sample | 490 DEV rows never selected on | MIXED | net gain +4.8 pp [+2.7, +7.0]; shrinkage −0.5 pp; GEPA's own score +12.8 pp | $4.27 | E3 — result |
| **E4** | GEPA-specific? | MIPROv2, SIMBA | PROMPT-OPTIMIZERS | gains 3.5–5.6 pp; re-read share 0.73–0.77 for all three | $2.46 | E4 — result |

## 2. What the paper can now claim, with the evidence for each

1. **A fired failure code is not evidence of failure.** Passing runs carry at least one code on 44–64 % (R1, two
   judges), 52.8 % (E2, second task model), 46–64 % (E5, MAST hand-made, two judges), 33.5 % (R6, Sonnet 5.5),
   50 % (E8b, MAST's own o1 annotator) and 94 % (E8, human experts). Five taxonomies, five judges or annotators,
   humans included: the pattern is not an artefact of an LLM judge or of induced taxonomies.
2. **A code can only track outcomes as far as failure is legible from the trace, and agreement checks neither.** On our
   five tasks a score-blind judge asked directly reads the outcome with AUC 0.55–0.75 (E1) and the taxonomy sits at
   that ceiling on 3 of 5; on answer-level failures (AG2 MMLU) MAST codes give AUC 0.54 (D6). Where failure is a
   visible process breakdown (Magentic-One on GAIA: trace length alone AUC 0.73), the same MAST modes give AUC 0.81
   and every mode has a positive lift (E8b). Whether a taxonomy is diagnostic is a property of the task–trace pair;
   annotator agreement measures neither.
3. **Even where codes separate outcomes, the codes that certify are rare ones and the frequent ones describe.** One of
   14 MAST modes at 177 traces, lost when repeated tasks are dropped (E8b); four rare MAST modes on AG2 / OlympiadBench
   (11–23 failing fires each) while the four most frequent fire on 19–29 % of successes and 51 % of successes carry a
   mode (E8c); one of 23 TRAIL categories at 17 passes (E8, 36 % false-positive rate
   at that size); one narrow Sonnet code (R6). Score-aware certification exists (R2), but on MAST it came from the score
   in the prompt: score-blind the same codes fire on 20 % of IFBench's passes (E5).
4. **Telling a failure apart is not telling which failure gets fixed.** Item history predicts which failures an
   optimizer fixes, AUC 0.829 vs AdaMAST 0.481 on 104 rows of five tasks, 0.693 outside the dead tier (E7); on LCB and
   GPQA, where codes were selective (pass-fire 17–23 %), they still predicted fixes at 0.64–0.67.
5. **A prompt optimizer's real gain is about 4–5 pp; its selection score reports about 13.** Out of sample the gain
   holds (+4.8 pp on rows no run selected on, no shrinkage; E3); GEPA's saved in-sample score says +12.8 pp. A re-read of
   the seed produces about three quarters of the apparent fixes and about half the real gain sits on items the seed
   solves sometimes — for GEPA, MIPROv2 and SIMBA alike (S1, E3, E4).

## 3. Open and pending

- E6 has two human labellers (κ 0.89; second added 2026-12-16). Fable's labels are the owner's own check, not paper
  evidence.
- One task model per test except E2; one seed per configuration; GAIA the only public process-visible corpus.
- Correction to the E8b plan: AG2's MMLU / GSM-Plus outcomes were already recovered in D6 by matching to their data
  sets; E8b complements D6 rather than replacing AG2.

Round E total: about $13.4 (E1–E4 $10.0, E5 / E7 with smokes $3.4, E8 / E8b / E8c $0).
