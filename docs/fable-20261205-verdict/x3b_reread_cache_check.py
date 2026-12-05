"""X3b: are same-parent re-reads in the saved GEPA traces independent rollouts, or cache hits?
Counts, per benchmark, the same-parent re-reads of a training row and how many changed outcome. No model call."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fable-20261204" / "replays"))
from fmlib import server_states
D = Path(__file__).resolve().parent.parent / "fable-20261204" / "data"
meta = json.loads((D / "run_meta.json").read_text())
tot = defaultdict(lambda: [0, 0, 0, 0])  # pairs, changed, fail->pass, first failed
for r in server_states():
    if not r["trace"]: continue
    m = meta.get(r["name"], {})
    key = (r["bench"], m.get("w", "glm(wafer)" if r["name"].startswith("loop/") else "?"), m.get("p", "wafer/us" if r["name"].startswith("loop/") else "?"))
    last = {}
    for t in r["trace"]:
        p, ids, old, new, child = t
        if old is None or p is None: continue
        for i, o in zip(ids, old):
            if (p, i) in last:
                tot[key][0] += 1
                tot[key][1] += int(abs(o - last[(p, i)]) > 1e-9)
                if last[(p, i)] < 1:
                    tot[key][3] += 1; tot[key][2] += int(o >= 1)
            last[(p, i)] = o
print(f"{'benchmark':<10}{'task model':<16}{'provider':<20}{'re-reads':>9}{'changed':>9}{'first failed':>14}{'then passed':>12}")
for k, v in sorted(tot.items(), key=lambda kv: str(kv[0])):
    print(f"{str(k[0]):<10}{k[1]:<16}{k[2]:<20}{v[0]:>9}{v[1]:>9}{v[3]:>14}{v[2]:>12}")
