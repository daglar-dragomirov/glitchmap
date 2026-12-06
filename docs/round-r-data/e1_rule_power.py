"""E1's rule simulated before the node pays (docs/SCREENS.md E1; experiments/screens/legibility.py).

Per task the judge's probability is drawn from a binormal model with a chosen true AUC, rounded to multiples of 10
(judges answer in round numbers, which makes ties), at E1's task sizes (fail / pass). R1 arm A2's any-code AUCs are
the comparison values the paper-level rule uses. 200 simulations per scenario, 500 bootstrap draws per interval.

    uv run --no-project python docs/round-r-data/e1_rule_power.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from statistics import NormalDist

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "screens"))
from legibility import auc_ci, verdict

SIZES = {"hotpot": (88, 112), "hover": (105, 95), "ifbench": (44, 156), "toolhop": (62, 86), "bfcl": (32, 115)}
A2 = {"hotpot": 0.58, "hover": 0.56, "ifbench": 0.77, "toolhop": 0.65, "bfcl": 0.58}
C = {"legible_lb": 0.70, "min_tasks": 3}
SCEN = {
    "all legible (true AUC 0.85)": dict.fromkeys(SIZES, 0.85),
    "all borderline (0.75)": dict.fromkeys(SIZES, 0.75),
    "all illegible (0.55)": dict.fromkeys(SIZES, 0.55),
    "QA illegible 0.60, IFBench / tools 0.85": {
        "hotpot": 0.60,
        "hover": 0.60,
        "ifbench": 0.85,
        "toolhop": 0.85,
        "bfcl": 0.85,
    },
    "legible 0.90 except IFBench at A2's level 0.77": {**dict.fromkeys(SIZES, 0.90), "ifbench": 0.77},
}


def sim_task(rng, nf, npass, true_auc):
    d = 2**0.5 * NormalDist().inv_cdf(true_auc)  # binormal: AUC = Phi(d / sqrt 2)
    risk = [round(min(1, max(0, 0.5 + 0.15 * (rng.gauss(d, 1)))) * 10) / 10 for _ in range(nf)]
    risk += [round(min(1, max(0, 0.5 + 0.15 * rng.gauss(0, 1))) * 10) / 10 for _ in range(npass)]
    return risk, [1] * nf + [0] * npass


def main(n=200):
    for name, aucs in SCEN.items():
        tally, per = {}, {ds: {"LEGIBLE": 0, "ILLEGIBLE": 0, "UNRESOLVED": 0} for ds in SIZES}
        rng = random.Random(name)
        for s in range(n):
            res = {}
            for ds, (nf, npass) in SIZES.items():
                risk, y = sim_task(rng, nf, npass, aucs[ds])
                lo, hi = auc_ci(risk, y, 500, s)
                v = "LEGIBLE" if lo >= C["legible_lb"] else ("ILLEGIBLE" if hi < C["legible_lb"] else "UNRESOLVED")
                per[ds][v] += 1
                res[ds] = {"verdict": v, "auc_read1_ci": [lo, hi], "r1_a2_auc_any_code": A2[ds]}
            tally[verdict(res, C)["verdict"]] = tally.get(verdict(res, C)["verdict"], 0) + 1
        print(f"{name:48s} " + "  ".join(f"{k} {100 * v / n:.1f} %" for k, v in sorted(tally.items())))
        print(" " * 49 + "  ".join(f"{ds}: L {100 * p['LEGIBLE'] / n:.0f} / I {100 * p['ILLEGIBLE'] / n:.0f}"
                                   for ds, p in per.items()))  # fmt: skip


if __name__ == "__main__":
    main()
