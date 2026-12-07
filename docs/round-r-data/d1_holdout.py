"""D1's stabilization share with the seed reads held out ($0; data: experiments/screens/data/gepa_fates.json).

D1 (docs/GLITCHMAP-NEXT-FABLE-20261205.md, y6b) binned each row by the seed's six reads and measured the seed's mean
with the same six reads, so part of its 61-71 % stabilization share is regression to the mean. Here
glitchmap.anatomy.gain_anatomy runs both ways: holdout=False (D1's estimator) and holdout=True (each seed read held out
in turn; the other five bin the row). "best" is the six best programs' reads of the row, one per run.

    uv run --no-project python docs/round-r-data/d1_holdout.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from glitchmap.anatomy import gain_anatomy  # noqa: E402

fates = json.loads((REPO / "experiments/screens/data/gepa_fates.json").read_text(encoding="utf-8"))["fates"]
for ds in ("hotpot", "hover", "ifbench"):
    runs = fates[ds]
    ids = sorted(runs[0]["seed"], key=int)
    seed = {i: [float(r["seed"][i]) for r in runs] for i in ids}
    best = {i: [float(r["best"][i]) for r in runs] for i in ids}
    line = []
    for h in (False, True):
        g = gain_anatomy(seed, best, holdout=h, n_boot=2000)
        lo, hi = g["flaky_share_ci"]
        line.append(f"holdout={h!s:5s} flaky share {g['flaky_share']:.3f} [{lo:.3f}, {hi:.3f}]")
    print(f"{ds:8s} net {100 * g['net_gain']:+.1f} pp | " + " | ".join(line))
