"""Rule power of node R6 (docs/SCREENS.md, standing rule of 2026-12-05): the one-task rule of
judgestrength.verdict_one on IFBench's 44 failing / 156 passing N1 traces, run through glitchmap.referee itself.

A simulated taxonomy has 12 codes; each code's two reads come from glitchmap.power._code_reads.
  good         a frontier judge that tracks outcomes: 2 real codes (fire on 30 % of failures, 2 % of passes,
               kappa 0.87) and 10 rare noise codes (5 % / 1 %, kappa 0.8)
  good-noisy   1 real code among 11 frequent noise codes (12 % / 5 %, kappa 0.7): certification must still find it
  borderline   1 weak real code (20 % / 3 %, kappa 0.75) among 11 frequent noise codes
  independent  agreement without validity: 12 frequent codes (12 % / 5 %, kappa 0.7), no real code
  luna-replay  R1's Luna judge on IFBench, code by code (below): how often a judge exactly like Luna is labelled
               dependent by sampling alone (Luna's C.8 missed certification on pass-fire by one passing trace)
Reports P(verdict) per scenario.

    uv run --no-project python docs/round-r-data/r6_rule_power.py [sims]
"""

from __future__ import annotations

import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "screens")]

from judgestrength import verdict_one  # noqa: E402

from glitchmap.power import _code_reads  # noqa: E402
from glitchmap.referee import Rollout, referee  # noqa: E402

N_FAIL, N_PASS = 44, 156
C = {"n_boot": 400, "dep_pass_fire": 0.15, "indep_pass_fire_lb": 0.10, "strong_lift_lb": 0.10}
REAL, WEAK, RARE, FREQ = (0.30, 0.02, 0.87), (0.20, 0.03, 0.75), (0.05, 0.01, 0.80), (0.12, 0.05, 0.70)
# R1's arm A2 on IFBench (Luna taxonomy + Luna judge, run edabb540), per code: fires on failures / 44, on passes / 156,
# test-retest kappa (point, clipped to [0, 1]); codes that fired at least once
LUNA = [(24, 36, 0.73), (30, 18, 0.71), (13, 14, 0.43), (4, 17, 0.71), (8, 8, 0.83), (5, 8, 0.65), (2, 8, 1.0),
        (1, 3, 0.49), (0, 3, 0.0), (3, 0, 0.85), (1, 1, 1.0), (0, 2, 1.0), (0, 1, 0.5), (0, 1, 0.66), (0, 1, 0.0),
        (0, 1, 1.0), (0, 1, 1.0), (0, 1, 0.0), (0, 1, 0.0)]  # fmt: skip
SCEN = {"good": [REAL] * 2 + [RARE] * 10, "good-noisy": [REAL] + [FREQ] * 11,
        "borderline": [WEAK] + [FREQ] * 11, "independent": [FREQ] * 12,
        "luna-replay": [(f / N_FAIL, p / N_PASS, max(0.0, k)) for f, p, k in LUNA]}  # fmt: skip


def one(rng: random.Random, codes, s: int) -> str:
    fail = [1] * N_FAIL + [0] * N_PASS
    r1 = [[] for _ in fail]
    r2 = [[] for _ in fail]
    for k, (pf, pp, kap) in enumerate(codes):
        a, b = _code_reads(rng, fail, pf, pp, kap)
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            if x:
                r1[i].append(f"C{k}")
            if y:
                r2[i].append(f"C{k}")
    rs = [Rollout(i, not f, r1[i], r2[i]) for i, f in enumerate(fail)]
    rep = referee(rs, n_boot=200, seed=s)
    arm = {"n_pass": N_PASS, "pass_fires": sum(1 for r in rs if r.passed and r.codes), "certified": rep.certified,
           "auc_any_code": 0.6,
           "codes": {k: {"certified": v.certified, "lift_ci": list(v.lift_ci)}
                     for k, v in rep.codes.items()}}  # fmt: skip
    return verdict_one({"ifbench": arm}, C, s)["verdict"]


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    for name, codes in SCEN.items():
        rng = random.Random(name)
        cnt = Counter(one(rng, codes, s) for s in range(n))
        print(f"{name:12s}", {k: round(v / n, 3) for k, v in sorted(cnt.items())})
