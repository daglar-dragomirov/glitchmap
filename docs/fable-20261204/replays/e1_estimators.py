"""E1: the library's map policy against alternatives, on every saved run whose candidates were read in full.

Runs: 74 RIDER-4D GEPA states from the research server (14 benchmarks, GLM 5.3 Flash and Qwen3-14B task models) plus the
G3 plain anchors plus the 20 complete whole runs of the rethink data. Kept: >= 8 candidates. 10 draws of the random
parts per run. Intervals: bootstrap over runs.

Run: python e1_estimators.py > ../out/e1_estimators.txt
"""
import math
import sys
from collections import defaultdict

import numpy as np
from fmlib import local_whole_runs, server_states
from harness import Replay, flip_table, metrics

DRAWS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
runs = [r for r in server_states() if not r["name"].startswith("loop/") or "/plain/" in r["name"]] + local_whole_runs()
runs = [r for r in runs if len(r["S"]) >= 8 and not np.isnan(r["S"]).any()]
print(f"runs kept: {len(runs)}; by benchmark: " + ", ".join(f"{b} {sum(1 for r in runs if r['bench'] == b)}" for b in sorted({r['bench'] for r in runs})))
big = [r for r in runs if r["n_val"] >= 100]
small = [r for r in runs if r["n_val"] < 100]
print(f"validation sets of >= 100 rows: {len(big)} runs; smaller (45-80 rows): {len(small)} runs\n")

benches = sorted({r["bench"] for r in runs})
prior_lobo = {b: flip_table([r for r in runs if r["bench"] != b]) for b in benches}

POL = {
    "lib: var rows + parent": dict(planner="var", estimator="parent"),
    "random rows + parent": dict(planner="random", estimator="parent"),
    "var rows + parent + audit shift 1.0": dict(planner="var", estimator="parent", shift=1.0),
    "var rows + parent + audit shift 0.3": dict(planner="var", estimator="parent", shift=0.3),
    "var rows + parent + JS audit shift": dict(planner="var", estimator="parent", shift="js"),
    "var rows + parent + EB audit shift": dict(planner="var", estimator="parent", shift="eb"),
    "random rows + parent + JS shift": dict(planner="random", estimator="parent", shift="js"),
    "var rows + calib + JS shift": dict(planner="var", estimator="calib", shift="js"),
    "pred rows + calib + JS shift": dict(planner="pred", estimator="calib", shift="js"),
    "var + parent + JS, top 25 %": dict(planner="var", estimator="parent", shift="js", top=0.25),
    "var + parent + JS, top 25 % audit 25 %": dict(planner="var", estimator="parent", shift="js", top=0.25, audit=0.25),
    "var + parent + JS, top 30 % audit 20 %": dict(planner="var", estimator="parent", shift="js", top=0.30, audit=0.20),
    "var rows + calib": dict(planner="var", estimator="calib"),
    "var rows + calib + shift 0.3": dict(planner="var", estimator="calib", shift=0.3),
    "pred rows + calib": dict(planner="pred", estimator="calib"),
    "pred rows + calib + shift 0.3": dict(planner="pred", estimator="calib", shift=0.3),
    "random rows + calib": dict(planner="random", estimator="calib"),
    "pred rows + calib, top 25 %": dict(planner="pred", estimator="calib", top=0.25),
    "lib, top 25 %": dict(planner="var", estimator="parent", top=0.25),
    "pred rows + calib, top 15 %": dict(planner="pred", estimator="calib", top=0.15),
    "lib, top 15 %": dict(planner="var", estimator="parent", top=0.15),
}


def one(run, kw, seed):
    kw = dict(kw)
    if kw.get("estimator") == "calib":
        kw["prior"] = prior_lobo[run["bench"]]
    return metrics(Replay(run, seed=seed, **kw).run())


res = {name: defaultdict(list) for name in POL}  # name -> run name -> [metrics per draw]
for name, kw in POL.items():
    for r in runs:
        for d in range(DRAWS):
            m = one(r, kw, 1000 * d + 7)
            if m:
                res[name][r["name"]].append(m)


def agg(name, subset):
    """Pooled over candidates (rmse) with a bootstrap over runs."""
    per = []
    for r in subset:
        ms = res[name].get(r["name"])
        if not ms:
            continue
        per.append({
            "se": sum(m["se"] for m in ms), "n": sum(m["n_late"] for m in ms), "sum": sum(m["sum_err"] for m in ms),
            "rows": np.mean([m["rows"] for m in ms]), "top3": np.mean([m["in_top3"] for m in ms]),
            "regret": np.mean([m["regret"] for m in ms]), "regret1": np.mean([m["regret_argmax"] for m in ms]),
            "lead": [m["leader_err"] for m in ms if m["leader_err"] is not None],
            "z": [z for m in ms for z in m["z"]],
        })
    return per


def rmse(per):
    return 100 * math.sqrt(sum(p["se"] for p in per) / max(1, sum(p["n"] for p in per)))


def boot(per, f, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per), size=(n, len(per)))
    bs = sorted(f([per[i] for i in row]) for row in idx)
    return f(per), bs[int(0.025 * n)], bs[int(0.975 * n) - 1]


def table(subset, title):
    print(f"--- {title} ({len(subset)} runs) ---")
    print(f"{'policy':<40} {'rows':>6} {'rmse pp [95 % over runs]':>26} {'bias':>6} {'leader bias':>11} {'top3':>6} {'regret':>7} {'argmax regret':>13} {'z sd':>5} {'cover95':>7}")
    base = agg("lib: var rows + parent", subset)
    for name in POL:
        per = agg(name, subset)
        if not per:
            continue
        r, lo, hi = boot(per, rmse)
        bias = 100 * sum(p["sum"] for p in per) / sum(p["n"] for p in per)
        lead = [x for p in per for x in p["lead"]]
        z = np.array([x for p in per for x in p["z"]])
        zs = f"{z.std():5.2f} {100 * (np.abs(z) <= 1.96).mean():6.1f}%" if len(z) else "    -       -"
        print(f"{name:<40} {100 * np.mean([p['rows'] for p in per]):5.1f}% {r:6.2f} [{lo:5.2f}, {hi:5.2f}]      {bias:+6.2f} {100 * np.mean(lead):+10.2f}  {100 * np.mean([p['top3'] for p in per]):5.1f}% {100 * np.mean([p['regret'] for p in per]):6.2f} {100 * np.mean([p['regret1'] for p in per]):12.2f}  {zs}")
    # paired differences in rmse to the library policy (bootstrap over runs)
    names = {r["name"] for r in subset}
    for name in ("random rows + parent", "var rows + parent + audit shift 1.0", "var rows + parent + JS audit shift", "var rows + parent + EB audit shift", "var rows + calib + JS shift", "pred rows + calib + JS shift"):
        per = agg(name, subset)
        pairs = list(zip(per, base))
        f = lambda ps: rmse([a for a, _ in ps]) - rmse([b for _, b in ps])
        d, lo, hi = boot(pairs, f)
        print(f"   rmse difference to the library policy, {name}: {d:+.2f} pp [{lo:+.2f}, {hi:+.2f}]")
    print()


table(big, "all runs with >= 100 validation rows")
for b in benches:
    sub = [r for r in runs if r["bench"] == b]
    if sub:
        table(sub, f"{b} (n_val {sub[0]['n_val']})")
glm = [r for r in big if r.get("stand") != "luna" and "r15" not in r["name"] and "r16" not in r["name"]]
table([r for r in big if "r15" in r["name"] or "r160" in r["name"] or "r161" in r["name"]], "Qwen3-14B task model runs (>= 100 rows)")
table(small, "validation sets under 100 rows")

# the learned table itself
num, den = flip_table(runs)
print("E[child | parent, pool solve rate] pooled over all runs (rows: parent failed / parent passed; columns: pool rate 0 | (0,.25] | (.25,.75] | (.75,1) | 1)")
print(np.round(num / den, 3))
print("weights:", np.round(den).astype(int))
for b in benches:
    nb, db = flip_table([r for r in runs if r["bench"] == b])
    print(f"{b:<10} fail: {np.round(nb[0] / np.maximum(db[0], 1e-9), 2)}  pass: {np.round(nb[1] / np.maximum(db[1], 1e-9), 2)}")
