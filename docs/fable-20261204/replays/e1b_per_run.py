"""E1b: per-run error of the library policy (var rows + parent imputation), to locate where it fails.

Run: python e1b_per_run.py > ../out/e1b_per_run.txt
"""
import math

import numpy as np
from fmlib import local_whole_runs, server_states
from harness import Replay, metrics

runs = [r for r in server_states() if not r["name"].startswith("loop/") or "/plain/" in r["name"]] + local_whole_runs()
runs = [r for r in runs if len(r["S"]) >= 8 and not np.isnan(r["S"]).any()]
loc = [r for r in runs if "stand" in r]
print("score ranges of graded benchmarks:")
for b in sorted({r["bench"] for r in runs}):
    v = np.concatenate([r["S"].ravel() for r in runs if r["bench"] == b])
    frac = float(((v != 0) & (v != 1)).mean())
    print(f"  {b:<10} min {v.min():.3f} max {v.max():.3f} mean {v.mean():.3f} share of values not in {{0,1}}: {100 * frac:.1f} %")
print()


def run_pol(r, draws=10, **kw):
    ms = [metrics(Replay(r, seed=1000 * d + 7, **kw).run()) for d in range(draws)]
    ms = [m for m in ms if m]
    se, n = sum(m["se"] for m in ms), sum(m["n_late"] for m in ms)
    return 100 * math.sqrt(se / n), 100 * sum(m["sum_err"] for m in ms) / n, ms


print("the 20 local whole runs (the rethink's R7 / G1u base): library policy vs random rows")
tot = {"lib": [0, 0], "rnd": [0, 0]}
for r in loc:
    a, ba, ma = run_pol(r, planner="var", estimator="parent")
    b, bb, mb = run_pol(r, planner="random", estimator="parent")
    for k, ms in (("lib", ma), ("rnd", mb)):
        tot[k][0] += sum(m["se"] for m in ms)
        tot[k][1] += sum(m["n_late"] for m in ms)
    print(f"  {r['name']:<34} cands {len(r['S']):>2} lib rmse {a:5.2f} bias {ba:+5.2f} | random rmse {b:5.2f} bias {bb:+5.2f}")
print(f"  pooled: lib {100 * math.sqrt(tot['lib'][0] / tot['lib'][1]):.2f} pp, random {100 * math.sqrt(tot['rnd'][0] / tot['rnd'][1]):.2f} pp   (G1u: 1.36 and 2.65)\n")

print("every server run: library policy; the largest single errors")
rows = []
for r in runs:
    if "stand" in r:
        continue
    a, ba, ma = run_pol(r, draws=5, planner="var", estimator="parent")
    S = r["S"]
    truth = S.mean(1)
    par = r["parents"]
    # the step sizes child - parent in this run
    d = [truth[c] - truth[par[c]] for c in range(1, len(S)) if par[c] is not None]
    errs = np.array(ma[0]["err"])
    rows.append((a, r["name"], r["bench"], len(S), r["n_val"], ba, 100 * float(np.abs(errs).max()), 100 * float(np.std(d)), 100 * float(truth.max() - truth[0])))
for a, name, b, k, n, ba, mx, sdd, gain in sorted(rows, reverse=True):
    print(f"  {name[:52]:<52} {b:<9} cands {k:>2} n {n:>3} rmse {a:6.2f} bias {ba:+6.2f} max|err| {mx:5.1f}  sd(child-parent) {sdd:5.1f}  best-seed {gain:+5.1f}")
