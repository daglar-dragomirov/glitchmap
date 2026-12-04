"""E3: how many rows does a candidate need?  Budget curve of the estimators, and the noise floor of a full read.

Part A (noise floor). The seed program is the same in every run of one benchmark contract, on the same validation rows,
with the same task model. The spread of its full validation mean across runs, and the share of rows on which two
evaluations disagree, measure how noisy one "true" full read is (GLM 5.3 Flash samples at temperature 0.6).

Part B (budget curve). Replays on every run with >= 100 validation rows and >= 8 candidates, 3 draws:
  raw subset mean     m random rows, no pairing (what item-subset methods estimate); analytic binomial value with the
                      finite-population correction, from each candidate's own row vector
  random + diff       random rows, unread = parent, shift 1.0  (the classical unbiased difference estimator)
  random + JS         the same with the positive-part James-Stein shrinkage of the shift
  var top + JS        top share by pool variance + random audit, JS shift (rows chosen by the map)
  library             var rows, unread = parent, no shift
Error is against the candidate's one realised full read.

Run: python e3_budget_curve.py > ../out/e3_budget_curve.txt
"""
import itertools
import json
import math
from collections import defaultdict

import numpy as np
from fmlib import H, local_whole_runs, server_states
from harness import Replay, metrics

allr = [r for r in server_states() if not r["name"].startswith("loop/") or "/plain/" in r["name"]] + local_whole_runs()
allr = [r for r in allr if len(r["S"]) >= 5 and not np.isnan(r["S"]).any()]
meta = json.loads((H / "data" / "run_meta.json").read_text())

print("=== A. noise floor of one full read: the seed program re-evaluated in independent runs ===")
for bench in ("hotpotqa", "hover", "ifbench", "livebench", "pupa", "aime"):
    sub = [r for r in allr if r["bench"] == bench and "stand" not in r and (meta.get(r["name"]) or {}).get("w", "glm").startswith("glm")]
    if len(sub) < 3:
        continue
    n = sub[0]["n_val"]
    sub = [r for r in sub if r["n_val"] == n]
    seeds = np.array([r["S"][0] for r in sub])
    # keep the modal seed program: runs whose seed vector correlates with the group (contracts with another seed program drop out)
    med = np.median(seeds.mean(1))
    keep = np.abs(seeds.mean(1) - med) < 0.08
    seeds = seeds[keep]
    dis = np.mean([np.mean((a >= 1) != (b >= 1)) for a, b in itertools.combinations(seeds, 2)])
    m = seeds.mean(1)
    p = m.mean()
    print(f"  {bench:<10} {len(seeds):>2} runs x {n} rows: seed mean {100 * p:.1f} %, sd of the full mean across runs {100 * m.std(ddof=1):.2f} pp "
          f"(pure item-binomial se of one mean {100 * math.sqrt(p * (1 - p) / n):.2f} pp); two evaluations disagree on {100 * dis:.1f} % of rows "
          f"-> rerun noise sd of a full mean {100 * math.sqrt(dis / 2 / n):.2f} pp")

runs = [r for r in allr if len(r["S"]) >= 8 and r["n_val"] >= 100]
print(f"\n=== B. budget curve: {len(runs)} runs with >= 100 validation rows ===")
DRAWS = 3
GRID = [(0.0, 0.10), (0.0, 0.20), (0.0, 0.30), (0.0, 0.46), (0.0, 0.60)]
VAR = [(0.05, 0.053), (0.10, 0.111), (0.20, 0.125), (0.30, 0.229), (0.40, 0.10), (0.25, 0.25), (0.45, 0.273)]


def pooled(pol_kw):
    se = n = rows = 0.0
    per = []
    for r in runs:
        s2 = n2 = 0.0
        for d in range(DRAWS):
            m = metrics(Replay(r, seed=1000 * d + 7, **pol_kw).run())
            if m:
                s2 += m["se"]
                n2 += m["n_late"]
                rows += m["rows"]
        per.append((s2, n2))
        se += s2
        n += n2
    f = lambda ps: 100 * math.sqrt(sum(a for a, _ in ps) / max(1, sum(b for _, b in ps)))
    rng = np.random.default_rng(0)
    bs = sorted(f([per[i] for i in rng.integers(0, len(per), len(per))]) for _ in range(600))
    return f(per), bs[15], bs[584], rows / (len(runs) * DRAWS)


def raw_subset(frac):
    """Analytic rmse of the mean of m random rows against the full mean, candidates after the 3 warm ones."""
    se = n = 0.0
    for r in runs:
        S = r["S"]
        nv = S.shape[1]
        m = max(2, round(frac * nv))
        for c in range(3, len(S)):
            v = S[c].var(ddof=1)
            se += v / m * (1 - m / nv)
            n += 1
    return 100 * math.sqrt(se / n)


print(f"{'policy':<34} {'rows read':>9} {'rmse pp [95 % over runs]':>26}")
for top, audit in GRID:
    for name, kw in (("random + diff (shift 1.0)", dict(planner="random", estimator="parent", shift=1.0)),
                     ("random + JS", dict(planner="random", estimator="parent", shift="js")),
                     ("random + parent, no shift", dict(planner="random", estimator="parent"))):
        r, lo, hi, rows = pooled(dict(top=top, audit=audit, **kw))
        print(f"{name:<34} {100 * rows:8.1f}% {r:6.2f} [{lo:5.2f}, {hi:5.2f}]")
    print(f"{'raw subset mean (analytic)':<34} {100 * audit:8.1f}% {raw_subset(audit):6.2f}")
for top, audit in VAR:
    r, lo, hi, rows = pooled(dict(planner="var", estimator="parent", shift="js", top=top, audit=audit))
    print(f"{'var top %.2f audit %.3f + JS' % (top, audit):<34} {100 * rows:8.1f}% {r:6.2f} [{lo:5.2f}, {hi:5.2f}]")
    if (top, audit) == (0.40, 0.10):
        r, lo, hi, rows = pooled(dict(planner="var", estimator="parent", top=top, audit=audit))
        print(f"{'library (var 0.40 / 0.10, no shift)':<34} {100 * rows:8.1f}% {r:6.2f} [{lo:5.2f}, {hi:5.2f}]")
