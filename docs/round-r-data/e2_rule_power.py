"""Rule power of node E2 (docs/SCREENS.md E2; standing rule of 2026-12-05): R1's rule on three tasks.

E2 judges fresh deepseek-v4-flash rollouts on HotpotQA, HoVer, IFBench (200 each) with a Luna-built AdaMAST taxonomy and
the Luna judge (arm A2 only). R1's rule (judgestrength.verdict) with its AUC condition adapted to three tasks
(min_low_auc 2: any-code AUC < 0.70 on at least 2 of 3). Passing traces per task are unknown before the harvest: GLM's
counts (112 / 95 / 156) and a weaker task model's (80 / 70 / 120) are both simulated. Per task a code is certified
with the probability glitchmap.power.certification_power gave R2's arms (real code 0.90, null 0.03), as in
r1_rule_power.py. Scenarios:
  dependent    the judge validates the taxonomy on this model: pass-fire 8 %, a real code on 2 of 3 tasks, AUC 0.80
  independent  agreement without validity, as R1: pass-fire 25 %, no real code, AUC 0.60
  r1like       R1's A2 numbers: pass-fire 44 %, no real code, AUC 0.58 / 0.56 / 0.77
  borderline   pass-fire 15 %, a real code on 1 task, AUC 0.68

    uv run --project . python docs/round-r-data/e2_rule_power.py [n_sims]
"""

from __future__ import annotations

import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "screens")]

from judgestrength import verdict  # noqa: E402

PASSES = {
    "glm-like": {"hotpot": 112, "hover": 95, "ifbench": 156},
    "weaker": {"hotpot": 80, "hover": 70, "ifbench": 120},
}
C = {"n_boot": 400, "dep_pass_fire": 0.15, "indep_pass_fire_lb": 0.10, "min_low_auc": 2}
SCEN = {"dependent": (0.08, 2, (0.80, 0.80, 0.80)), "independent": (0.25, 0, (0.60, 0.60, 0.60)),
        "r1like": (0.44, 0, (0.58, 0.56, 0.77)), "borderline": (0.15, 1, (0.68, 0.68, 0.68))}  # fmt: skip

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    for pname, passes in PASSES.items():
        for name, (pf, real, aucs) in SCEN.items():
            rng = random.Random(f"{pname}:{name}")
            cnt = Counter()
            for s in range(n):
                arms = {}
                for k, (ds, npass) in enumerate(passes.items()):
                    cert = rng.random() < (0.90 if k < real else 0.03)
                    fires = sum(rng.random() < pf for _ in range(npass))
                    a = aucs[k] + rng.gauss(0, 0.04)
                    codes = ["C"] if cert else []
                    arms[ds] = {"n_pass": npass, "pass_fires": fires, "certified": codes, "auc_any_code": a}
                cnt[verdict(arms, C, s)["verdict"]] += 1
            print(f"{pname:9s} {name:12s}", {k: round(v / n, 3) for k, v in sorted(cnt.items())})
