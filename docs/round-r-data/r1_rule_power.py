"""Rule power of node R1 (docs/SCREENS.md, standing rule of 2026-12-05).

The five tasks' passing traces (N1 / N3: HotpotQA 112, HoVer 95, IFBench 156, ToolHop 86, BFCL 115). Per task a code
is certified with the probability glitchmap.power.certification_power gave R2's arms (real code 0.90, null 0.03).
  dependent    the strong judge is a good judge: true pass-fire 8 %, a real code on 3 of 5 tasks, AUC 0.80
  independent  agreement without validity: true pass-fire 25 %, no real code, AUC 0.60
  borderline   true pass-fire 15 %, a real code on 1 task, AUC 0.68
Reports P(verdict) per scenario.

    uv run --no-project python docs/round-r-data/r1_rule_power.py
"""

from __future__ import annotations

import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "screens")]

from judgestrength import verdict  # noqa: E402

PASSES = {"hotpot": 112, "hover": 95, "ifbench": 156, "toolhop": 86, "bfcl": 115}
C = {"n_boot": 400, "dep_pass_fire": 0.15, "indep_pass_fire_lb": 0.10}
SCEN = {"dependent": (0.08, 3, 0.80), "independent": (0.25, 0, 0.60), "borderline": (0.15, 1, 0.68)}

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    for name, (pf, real, a) in SCEN.items():
        rng = random.Random(name)
        cnt = Counter()
        for s in range(n):
            arms = {}
            for k, (ds, npass) in enumerate(PASSES.items()):
                cert = rng.random() < (0.90 if k < real else 0.03)
                arms[ds] = {"n_pass": npass, "pass_fires": sum(rng.random() < pf for _ in range(npass)),
                            "certified": ["C"] if cert else [], "auc_any_code": a + rng.gauss(0, 0.04)}  # fmt: skip
            cnt[verdict(arms, C, s)["verdict"]] += 1
        print(f"{name:12s}", {k: round(v / n, 3) for k, v in sorted(cnt.items())})
