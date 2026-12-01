"""Collect the xm runs: DEV per item, paired differences with 95 % bootstrap CIs, cost per arm, method diagnostics.

Usage: python analyze.py XM_ROOT OUT_JSON [ARMS]   (ARMS comma-separated; default gepa,adamast,glitchmap)

Arms (one seed, seed 0, as in RIDER-4D's anchors):
  gepa       RIDER-4D's official dspy.GEPA programs (R162 / R168 / R166), re-evaluated on DEV300 through
             open-inference (no re-optimization; the anchors were optimized on GMICloud)
  adamast    GEPA + the GEPA team's taxonomy enricher (official hook + their judge) + stock AdaMAST taxonomy
  glitchmap  GEPA + GLITCHMAP
Pairing: same dataset, same DEV item. The bootstrap resamples DEV items (10 000 draws).
Cost: from the budget proxy's ledger, rows of the run's tags inside the run's time window.
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
ARMS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["gepa", "adamast", "glitchmap"]
DSS = ["hotpot", "ifbench", "hover"]
PAIRS = tuple((a, "gepa") for a in ARMS if a != "gepa") + tuple(
    p
    for p in (("glitchmap", "adamast"), ("glitchmap-online", "glitchmap"), ("glitchmap-online", "adamast"))
    if p[0] in ARMS and p[1] in ARMS
)


def boot_ci(diffs: dict[str, float], n: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    vals = [diffs[k] for k in sorted(diffs)]
    point = sum(vals) / len(vals)
    rng = random.Random(seed)
    bs = sorted(sum(vals[rng.randrange(len(vals))] for _ in vals) / len(vals) for _ in range(n))
    return point, bs[int(0.025 * n)], bs[int(0.975 * n) - 1]


runs: dict[tuple[str, str], dict] = {}
for p in ROOT.glob("runs/*/*/result.json"):
    r = json.loads(p.read_text())
    if r.get("seed", 0) == 0:
        r["_finished"] = p.stat().st_mtime
        runs[(r["ds"], r["arm"])] = r
ledger = [json.loads(line) for line in (ROOT / "ledger.jsonl").read_text().splitlines() if line.strip()]


def run_cost(ds: str, arm: str) -> dict[str, float]:
    r = runs[(ds, arm)]
    if arm == "gepa" and not r.get("opt_wall_s"):  # the original run: re-evaluated anchors, not re-optimized
        tags = {f"{ds}-gepa-reeval-task": "task"}
        start = r["_finished"] - (r.get("wall_s") or 0) - 600
    else:
        tags = {f"{ds}-{arm}-s0-{role}": role for role in ("task", "reflect", "judge")}
        start = r["_finished"] - (r.get("opt_wall_s") or 0) - (r.get("dev_wall_s") or 0) - 300
    c: dict[str, float] = defaultdict(float)
    for row in ledger:
        role = tags.get(row["tag"])
        if role and row["t"] >= start and row["t"] <= r["_finished"] + 5:
            c[role] += row.get("cost") or 0.0
    return {k: round(v, 4) for k, v in c.items()}


report: dict = {"datasets": {}, "pooled": {}, "cost": {}, "runs": [], "taxonomies": {}}
pooled: dict[str, dict[str, float]] = {f"{a}-{b}": {} for a, b in PAIRS}
for ds in DSS:
    if not all((ds, a) in runs for a in ARMS):
        continue
    d: dict = {"n_dev": len(runs[(ds, "gepa")]["dev"]), "mean": {}, "paired": {}}
    base = ROOT / "runs" / ds / "base" / "result.json"
    if base.exists():
        d["mean"]["base"] = json.loads(base.read_text())["dev_mean"]
    for a in ARMS:
        d["mean"][a] = runs[(ds, a)]["dev_mean"]
    d["gepa_original_gmicloud"] = runs[(ds, "gepa")].get("dev_mean_original_gmicloud")
    for x, y in PAIRS:
        dx, dy = runs[(ds, x)]["dev"], runs[(ds, y)]["dev"]
        diffs = {k: dx[k] - dy[k] for k in dx.keys() & dy.keys()}
        for k, v in diffs.items():
            pooled[f"{x}-{y}"][f"{ds}:{k}"] = v
        pt, lo, hi = boot_ci(diffs)
        d["paired"][f"{x}-{y}"] = {
            "diff_pp": round(100 * pt, 2),
            "ci_pp": [round(100 * lo, 2), round(100 * hi, 2)],
            "items_better": sum(v > 0 for v in diffs.values()),
            "items_worse": sum(v < 0 for v in diffs.values()),
            "n": len(diffs),
        }
    report["datasets"][ds] = d
for k, diffs in pooled.items():
    if diffs:
        pt, lo, hi = boot_ci(diffs)
        report["pooled"][k] = {
            "diff_pp": round(100 * pt, 2),
            "ci_pp": [round(100 * lo, 2), round(100 * hi, 2)],
            "n_items": len(diffs),
        }
for (ds, a), r in sorted(runs.items()):
    if a not in ARMS:
        continue
    c = run_cost(ds, a)
    row = {
        "ds": ds,
        "arm": a,
        "dev_mean": round(r["dev_mean"], 4),
        "metric_calls": r.get("metric_calls"),
        "candidates": r.get("candidates"),
        "val_best": r.get("val_best"),
        "usd": c,
        "usd_total": round(sum(c.values()), 4),
        "opt_wall_min": round((r.get("opt_wall_s") or 0) / 60, 1),
        "code": r.get("code"),
    }
    if a == "adamast":
        row["enricher"] = r.get("summary")
    if a.startswith("glitchmap"):
        if r.get("online"):
            row["online"] = {
                "recerts": r["online"].get("recerts"),
                "final": r["online"].get("final"),
                "added": [
                    e.get("mode_id")
                    for e in r["online"].get("lineage", [])
                    if e.get("action") == "add" and "online" in str(e.get("detail"))
                ],
            }
        plans = r.get("plans") or []
        row["plans"] = {
            "mutations": len(plans),
            "targeted": sum(p["mode"] is not None for p in plans),
            "judged_runs": sum(p["judged"] for p in plans),
            "verdicts": {
                v: sum(p.get("verdict") == v for p in plans) for v in ("fixed", "harm", "no_effect", "inconclusive")
            },
        }
    report["runs"].append(row)
for a in ARMS:
    rs = [x for x in report["runs"] if x["arm"] == a]
    report["cost"][a] = {
        "usd_total": round(sum(x["usd_total"] for x in rs), 4),
        "usd_judge": round(sum(x["usd"].get("judge", 0.0) for x in rs), 4),
    }
prep: dict[str, float] = defaultdict(float)
for row in ledger:
    for key in ("harvest", "gmfit", "adamast-gen"):
        if key in row["tag"]:
            prep[f"{row['tag'].split('-')[0]}-{key}"] += row.get("cost") or 0.0
report["cost"]["taxonomy_preparation"] = {k: round(v, 4) for k, v in sorted(prep.items())}
report["cost"]["ledger_total_usd"] = round(sum(row.get("cost") or 0.0 for row in ledger), 4)
report["cost"]["non_glm_requests"] = sum(1 for row in ledger if row.get("requested_model"))
for ds in DSS:
    t = {}
    man = ROOT / "tax" / ds / "adamast" / "manifest.json"
    if man.exists():
        m = json.loads(man.read_text())
        acc = m.get("acceptance", {})
        codes = json.loads((ROOT / "tax" / ds / "adamast" / "taxonomy.json").read_text()).get("codes", [])
        t["adamast"] = {
            "status": m.get("status"),
            "codes": len(codes),
            "kappa": acc.get("final_kappa"),
            "kappa_ci": acc.get("final_kappa_ci95"),
            "coverage": acc.get("final_coverage"),
            "n_subjects": acc.get("final_kappa_n_subjects"),
        }
    gt = ROOT / "tax" / ds / "glitchmap-taxonomy.json"
    if gt.exists():
        g = json.loads(gt.read_text())
        cert = g.get("certification", {})
        t["glitchmap"] = {
            "modes": sum(1 for m in g["modes"] if m["origin"] != "signal"),
            "certified": [m["id"] + " " + m["name"] for m in g["modes"] if m["status"] == "certified"],
            "coverage": cert.get("coverage"),
            "coverage_ci": cert.get("coverage_ci"),
            "macro_kappa_used": cert.get("macro_kappa_used"),
            "n_failed": cert.get("n_failed"),
            "n_passed": cert.get("n_passed"),
        }
    report["taxonomies"][ds] = t
OUT.write_text(json.dumps(report, indent=1, default=str))
print(json.dumps({k: report[k] for k in ("pooled", "cost")}, indent=1))
for ds, d in report["datasets"].items():
    print(ds, {a: round(100 * v, 2) for a, v in d["mean"].items()}, json.dumps(d["paired"]))
