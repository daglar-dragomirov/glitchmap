"""Collect the xm runs: DEV per item, paired differences with 95 % bootstrap CIs, cost per arm from the proxy ledger.

Usage: python analyze.py XM_ROOT OUT_JSON
Pairing: same dataset, same seed, same DEV item. Pooled over seeds (and over datasets for the overall row) by
averaging item-level differences; the bootstrap resamples DEV items (the unit that generalizes), keeping each item's
seeds together.
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
ARMS = ["gepa", "adamast", "glitchmap"]
DSS = ["hotpot", "ifbench", "hover"]


def boot_ci(items: dict[str, list[float]], n: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    """items: item -> list of per-seed differences. Mean over items of the per-item mean; bootstrap over items."""
    keys = sorted(items)
    vals = [sum(items[k]) / len(items[k]) for k in keys]
    point = sum(vals) / len(vals)
    rng = random.Random(seed)
    bs = sorted(sum(vals[rng.randrange(len(vals))] for _ in vals) / len(vals) for _ in range(n))
    return point, bs[int(0.025 * n)], bs[int(0.975 * n) - 1]


runs = {}
for p in ROOT.glob("runs/*/*/result.json"):
    r = json.loads(p.read_text())
    runs[(r["ds"], r["arm"], r.get("seed"))] = r
cost = defaultdict(float)
calls = defaultdict(int)
for line in (ROOT / "ledger.jsonl").read_text().splitlines():
    row = json.loads(line)
    cost[row["tag"]] += row.get("cost") or 0.0
    calls[row["tag"]] += 1

report = {"datasets": {}, "pooled": {}, "cost": {}, "runs": []}
pooled = {f"{a}-{b}": defaultdict(list) for a, b in (("adamast", "gepa"), ("glitchmap", "gepa"), ("glitchmap", "adamast"))}
for ds in DSS:
    seeds = sorted({s for (d, a, s) in runs if d == ds and a in ARMS})
    full = [s for s in seeds if all((ds, a, s) in runs for a in ARMS)]
    if not full:
        continue
    d = {"seeds": full, "n_dev": len(runs[(ds, "gepa", full[0])]["dev"]), "mean": {}, "per_seed": {}, "paired": {}}
    if (ds, "base", None) in runs:
        b = runs[(ds, "base", None)]["dev"]
        d["mean"]["base"] = sum(b.values()) / len(b)
    for a in ARMS:
        d["mean"][a] = sum(runs[(ds, a, s)]["dev_mean"] for s in full) / len(full)
        d["per_seed"][a] = [round(runs[(ds, a, s)]["dev_mean"], 4) for s in full]
    for x, y in (("adamast", "gepa"), ("glitchmap", "gepa"), ("glitchmap", "adamast")):
        items = defaultdict(list)
        for s in full:
            dx, dy = runs[(ds, x, s)]["dev"], runs[(ds, y, s)]["dev"]
            for k in dx.keys() & dy.keys():
                items[k].append(dx[k] - dy[k])
                pooled[f"{x}-{y}"][f"{ds}:{k}"].append(dx[k] - dy[k])
        pt, lo, hi = boot_ci(items)
        wins = sum(1 for v in items.values() if sum(v) > 0)
        losses = sum(1 for v in items.values() if sum(v) < 0)
        d["paired"][f"{x}-{y}"] = {"diff_pp": round(100 * pt, 2), "ci_pp": [round(100 * lo, 2), round(100 * hi, 2)],
                                   "items_better": wins, "items_worse": losses}
    report["datasets"][ds] = d
for k, items in pooled.items():
    if items:
        pt, lo, hi = boot_ci(items)
        report["pooled"][k] = {"diff_pp": round(100 * pt, 2), "ci_pp": [round(100 * lo, 2), round(100 * hi, 2)],
                               "n_items": len(items)}
for (ds, a, s), r in sorted(runs.items(), key=lambda x: str(x[0])):
    if a not in ARMS:
        continue
    tag = f"{ds}-{a}-s{s}"
    c = {role: round(cost[f"{tag}-{role}"], 4) for role in ("task", "reflect", "judge")}
    report["runs"].append({"ds": ds, "arm": a, "seed": s, "dev_mean": round(r["dev_mean"], 4),
                           "val_best": r.get("val_best"), "metric_calls": r.get("metric_calls"),
                           "candidates": r.get("candidates"), "usd": c, "usd_total": round(sum(c.values()), 4),
                           "opt_wall_min": round((r.get("opt_wall_s") or 0) / 60, 1)})
for a in ARMS:
    rs = [x for x in report["runs"] if x["arm"] == a]
    report["cost"][a] = {"runs": len(rs), "usd_total": round(sum(x["usd_total"] for x in rs), 4),
                         "usd_judge": round(sum(x["usd"]["judge"] for x in rs), 4)}
prep = {k: round(v, 4) for k, v in cost.items() if any(t in k for t in ("harvest", "gmfit", "adamast-gen", "base"))}
report["cost"]["preparation"] = prep
report["cost"]["total_ledger_usd"] = round(sum(cost.values()), 4)
OUT.write_text(json.dumps(report, indent=1))
print(json.dumps({k: report[k] for k in ("pooled", "cost")}, indent=1))
for ds, d in report["datasets"].items():
    print(ds, {a: round(100 * v, 1) for a, v in d["mean"].items()}, d["paired"])
