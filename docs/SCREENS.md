# GLITCHMAP screens — log

Append-only record of the orx iterations (project `glitchmap`, id `d1396446-4d10-4a0c-afe8-798cc6fe8ca7`, fixed
command `sh experiments/screens/run.sh`). Each node differs only by its committed `experiments/screens/node.json` and
code; the result block of every run is quoted from its log.

**Why screens and not whole GEPA runs.** In the GPT-6 Luna run (`results/xm-luna-20261202/`) two HoVer arms that
injected nothing — plain GEPA re-runs in effect — scored 65.3 and 63.7 against 70.3 for the GEPA arm, with per-item
intervals that exclude zero. Run-to-run variance of a single GEPA optimization is several points, so one-seed
whole-run comparisons cannot rank diagnostic methods. The proposal screen (PS, `experiments/screens/ps.py`) removes
that chain: same parent, same minibatch traces, the arms differ only in what the reflection LM is shown; every child
is scored on the same PARETO items; `plain_b` (a second plain sample) gives the null.

Common setting unless a node says otherwise: task model GLM 5.3 Flash on `wafer/us`, GPT-6 Luna (effort medium) as
reflection LM and judge, the Luna taxonomies of `results/xm-luna-20261202/`, parents from that run's GEPA arm,
HotpotQA and IFBench, gain = child − parent on 60 PARETO items, 95 % bootstrap over mutations.

## PS0 — baseline (node 71010c99, run cb16d7fd, commit 35b4a74), 2026-12-02 02:05–03:05

6 parents × 3 minibatches = 18 mutations per benchmark; $2.15, 47.8 min.

| gain over parent, pp | HotpotQA | IFBench |
|---|---|---|
| plain | +2.22 [−1.48, +5.37] | +1.76 [+0.09, +3.33] |
| plain_b (null) | +0.56 [−4.17, +4.63] | +2.08 [+0.32, +3.61] |
| AdaMAST enricher | +0.46 [−6.76, +5.46] (4 / 18 enriched) | +2.18 [+0.19, +4.07] (18 / 18) |
| GLITCHMAP frozen | −0.19 [−5.09, +3.89] (4 / 18) | +1.48 [−0.79, +3.56] (10 / 18) |
| plain_b − plain | −1.67 [−5.19, +1.48] | +0.32 [−1.16, +2.08] |
| AdaMAST − plain | −1.76 [−8.98, +2.69] | +0.42 [−1.39, +2.04] |
| GLITCHMAP − plain | −2.41 [−6.20, +0.37] | −0.28 [−1.57, +1.02] |

Reading: no enricher makes a mutation better than plain reflection; every difference is inside the plain-vs-plain
null. A failure-mode label adds nothing a strong reflection LM does not already read off three traces with their
feedback. Next: give the reflection what three traces cannot show (PS1).

## PS1 — evidence beyond the minibatch (node d6d4e9ba, run 8797b956, commit 5bc2f45), started 2026-12-02 03:25

Arms: plain, plain_b, glitchmap (as PS0), glitchmap_bank (+3 earlier failed examples of the same component where the
planned mode fired, with the mode named), plain_bank (+3 random earlier failed examples, no mode texts: the
more-examples control). 8 parents × 3 minibatches. Decision: glitchmap_bank − plain_bank > 0 where enriched.
