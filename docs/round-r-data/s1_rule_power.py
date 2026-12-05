"""Rule power of node S1 (docs/SCREENS.md, standing rule of 2026-12-05): simulate the panel before paying for it.

Nine tasks with S1's row counts; each row has a true seed pass probability: 30 % never (0), 35 % flaky (uniform
0.15-0.85), 35 % always (1). The seed is read 6 times, the best programs 4 times. Scenarios:
  aa      best = seed (no gain)                                                    -> GENERAL must be rare
  null    the gain sits on never rows (30 % of them go to 0.6), flaky rows unchanged -> GENERAL must be rare
  effect  D1's size: flaky rows +0.25 (capped), 5 % of never rows go to 0.5           -> GENERAL should be likely
  weak    half of D1: flaky rows +0.12                                              -> reported
`rule` is the full S1 rule (>= 4 tasks with net gain > 0, pooled net gain lower bound > 0, then the verdict).

    uv run --no-project python docs/round-r-data/s1_rule_power.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "screens")]

from rereadpanel import decide  # noqa: E402

from glitchmap.power import rule_check  # noqa: E402

ROWS = {"aime": 45, "bfcl": 49, "bird": 50, "gpqa": 45, "lcb": 80, "livebench": 121, "natplan": 50, "pupa": 111,
        "toolhop": 50}  # fmt: skip
C = {"pass_score": 1.0, "n_boot": 300, "flaky_lb": 0.40, "reread_lb": 0.20, "min_tasks": 4}


def panel(kind: str):
    def gen(rng):
        seed, best = {}, {}
        for ds, n in ROWS.items():
            for i in range(n):
                u = rng.random()
                p = 0.0 if u < 0.30 else (1.0 if u > 0.65 else rng.uniform(0.15, 0.85))
                q = p
                if kind == "null" and p == 0 and rng.random() < 0.30:
                    q = 0.6
                elif kind == "effect":
                    q = min(1.0, p + 0.25) if 0 < p < 1 else (0.5 if p == 0 and rng.random() < 0.05 else p)
                elif kind == "weak" and 0 < p < 1:
                    q = min(1.0, p + 0.12)
                seed[(ds, i)] = [float(rng.random() < p) for _ in range(6)]
                best[(ds, i)] = [float(rng.random() < q) for _ in range(4)]
        return seed, best

    return gen


def verdict(data) -> str:
    seed, best = data
    pos = 0
    for ds in ROWS:
        ks = [k for k in seed if k[0] == ds]
        g = sum(sum(best[k]) / 4 - sum(seed[k]) / 6 for k in ks)
        pos += g > 0
    return "NO ANSWER" if pos < C["min_tasks"] else decide(seed, best, C)["verdict"]


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    scen = {k: panel(k) for k in ("aa", "null", "effect", "weak")}
    general = rule_check(lambda d: verdict(d) == "GENERAL", scen, n_sims=n, seed=0)
    notgen = rule_check(lambda d: verdict(d) == "NOT GENERAL", scen, n_sims=n, seed=0)
    print("P(GENERAL)    ", general["pass"], general["warnings"])
    print("P(NOT GENERAL)", notgen["pass"])
