"""X3: is P1's "hard rows are repaired 5-8x more often than dead rows" a property of the proposer, or of the rows?

P1 (run 323267fc) had no arm in which the parent is simply run again. A "hard" row is by definition a row that
candidates solve 5-50 % of the time, so a second read of the SAME parent may pass it without any proposal.
The null is measurable for free: GEPA runs the parent on its reflection minibatch in every iteration, so the saved
traces hold many (parent, training row) pairs read two or more times by the same program.

For each GLM run of a benchmark, training rows are classed from the OTHER runs only (as in E9 / P1: dead <= 5 %
solved of >= 6 observations, hard 5-50 %, easy > 50 %). Then, with the parent's first read of a row failed:
  re-roll rate   P(the same parent passes the row at its next read)            <- no proposal involved
  repair rate    P(the child proposed in that iteration passes the row)         <- what E9 / P1 call "repair"
Bootstrap over runs. No model call.
"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fable-20261204" / "replays"))
from fmlib import server_states, local_whole_runs
D = Path(__file__).resolve().parent.parent / "fable-20261204" / "data"
meta = json.loads((D / "run_meta.json").read_text())

runs = [r for r in server_states() if (not r["name"].startswith("loop/") or "/plain/" in r["name"])] + local_whole_runs()
runs = [r for r in runs if r["trace"] and len(r["S"]) >= 3]
for r in runs:
    r["n_train"] = 1 + max(i for t in r["trace"] for i in (t[1] or [0]))
    r["w"] = meta.get(r["name"], {}).get("w", "glm-5.3-flash" if (r["name"].startswith("loop/") or r.get("stand")) else "?")
groups = defaultdict(list)
for r in runs:
    if "qwen" in r["w"]:
        continue
    groups[(r["bench"], r["n_train"])].append(r)
groups = {k: v for k, v in groups.items() if len(v) >= 3 and k[0] in ("hotpotqa", "hover", "ifbench", "livebench", "aime", "pupa")}

def obs(r):
    out = []
    for t in r["trace"]:
        if t[2] is None: continue
        new = t[3] if t[3] is not None else [None] * len(t[1])
        for i, o, nw in zip(t[1], t[2], new):
            out.append((i, o >= 1))
            if nw is not None: out.append((i, nw >= 1))
    return out

cells = []  # (bench, run, class, kind, passed)   kind in {"reroll", "repair"}; parent's read failed
rr_pairs = defaultdict(int)
for (bench, n_train), rs in sorted(groups.items()):
    num = np.zeros((len(rs), n_train)); den = np.zeros((len(rs), n_train))
    for k, r in enumerate(rs):
        for i, s in obs(r):
            num[k, i] += s; den[k, i] += 1
    for k, r in enumerate(rs):
        on, od = num.sum(0) - num[k], den.sum(0) - den[k]
        rate = np.where(od >= 6, on / np.maximum(od, 1), np.nan)
        cls = lambda i: "unknown" if np.isnan(rate[i]) else ("dead" if rate[i] <= 0.05 else ("hard" if rate[i] <= 0.5 else "easy"))
        last = {}  # (parent, row) -> previous read of the same parent on the row
        for t in r["trace"]:
            p, ids, old, new, child = t
            if old is None or p is None: continue
            for j, i in enumerate(ids):
                o = old[j] >= 1
                if (p, i) in last:
                    rr_pairs[bench] += 1
                    if not last[(p, i)]:
                        cells.append((bench, id(r), cls(i), "reroll", o))
                last[(p, i)] = o
                if new is not None and not o:
                    cells.append((bench, id(r), cls(i), "repair", new[j] >= 1))

def boot(sub, n=1000, seed=0):
    by = defaultdict(list)
    for x in sub: by[x[1]].append(x[4])
    keys = list(by); rng = np.random.default_rng(seed)
    if not sub: return (float("nan"),) * 3
    pt = 100 * np.mean([x[4] for x in sub]); vals = []
    for _ in range(n):
        s = [v for k in rng.integers(0, len(keys), len(keys)) for v in by[keys[k]]]
        if s: vals.append(100 * np.mean(s))
    return pt, float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))

print("groups: " + ", ".join(f"{b} x{len(v)}" for (b, n), v in sorted(groups.items())))
print("same-parent re-reads of a training row (all outcomes): " + ", ".join(f"{b} {n}" for b, n in sorted(rr_pairs.items())))
for scope in ("hotpotqa", "hover", "ifbench", "ALL"):
    print(f"\n=== {scope}: parent failed the row at this read ===")
    print(f"  {'class':<8}{'re-roll: same parent passes at its next read':<52}{'repair: the child passes (E9/P1 definition)':<50}{'repair - re-roll'}")
    for c in ("dead", "hard", "easy"):
        a = [x for x in cells if x[2] == c and x[3] == "reroll" and (scope == "ALL" or x[0] == scope)]
        b = [x for x in cells if x[2] == c and x[3] == "repair" and (scope == "ALL" or x[0] == scope)]
        if not a or not b: continue
        ra, rb = boot(a), boot(b)
        print(f"  {c:<8}{f'{ra[0]:5.1f} % [{ra[1]:4.1f}, {ra[2]:4.1f}] (n {len(a)})':<52}{f'{rb[0]:5.1f} % [{rb[1]:4.1f}, {rb[2]:4.1f}] (n {len(b)})':<50}{rb[0]-ra[0]:+.1f} pp")
    for kind in ("reroll", "repair"):
        h = [x[4] for x in cells if x[2] == "hard" and x[3] == kind and (scope == "ALL" or x[0] == scope)]
        d = [x[4] for x in cells if x[2] == "dead" and x[3] == kind and (scope == "ALL" or x[0] == scope)]
        if h and d and np.mean(d) > 0:
            print(f"  ratio hard / dead, {kind}: {np.mean(h)/np.mean(d):.2f}")
print("\nP1 (randomized, run 323267fc) for comparison: repair dead 6.62 % / 3.24 %, hard 35.98 % / 27.36 %, easy 55.56 % / 57.58 % (HotpotQA / HoVer)")
print("G2 (run 41127738): a failed minibatch item fails again when the SAME parent is re-run in 93/133 = 69.9 % (HotpotQA) and 102/138 = 73.9 % (HoVer)")
print("   -> re-roll rate over all training rows 30.1 % / 26.1 %, with no proposal at all.")
