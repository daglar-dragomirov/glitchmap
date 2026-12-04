"""E9: what should a reflection minibatch contain?  (the matrix as a guide for the proposer, not the evaluator)

Every GEPA iteration picks a parent, runs it on a small random minibatch of TRAINING rows, reflects on the traces and
proposes a child; the child is kept only if it beats the parent on the same minibatch, and then pays a full validation
pass. The saved traces hold, per iteration with a proposal: parent, minibatch rows, the parent's and the child's
scores on them, and the new candidate (if kept).

NOTE: minibatch ids index the training rows, not the validation rows, so the validation matrix says nothing about them
(a first version of this replay joined them and was wrong; it was discarded). The training-side map is built from the
traces themselves: every (row, score) a parent or a child produced on a training row, in all runs of one benchmark.
For a run R each training row is classed from the OTHER runs only (leave-one-run-out), so the class is something a
portable map would have known before R started:
  dead       solved in <= 5 % of the other runs' observations (at least 6 observations)
  hard       5-50 %
  easy       > 50 %   (a parent failing here is mostly sampling noise or a regression)

Statistics:
  repair rate   P(child solves | parent failed) by row class; break rate P(child fails | parent solved)
  per iteration by composition of the parent's failures: accepted (child kept), improved (child's validation mean above
  the parent's), new best, yield = max(0, child - best so far) in pp of validation
Intervals: bootstrap over runs.

Run: python e9_reflection_minibatch.py > ../out/e9_reflection_minibatch.txt
"""
from collections import defaultdict

import numpy as np
from fmlib import local_whole_runs, server_states

runs = [r for r in server_states() if not r["name"].startswith("loop/") or "/plain/" in r["name"]] + local_whole_runs()
runs = [r for r in runs if len(r["S"]) >= 5 and not np.isnan(r["S"]).any() and r["trace"]]
for r in runs:
    r["n_train"] = 1 + max(i for t in r["trace"] for i in (t[1] or [0]))
groups = defaultdict(list)
for r in runs:
    groups[(r["bench"], r["n_train"])].append(r)
groups = {k: v for k, v in groups.items() if len(v) >= 3}
print("groups (benchmark, training rows): " + ", ".join(f"{b} {n} x{len(v)}" for (b, n), v in sorted(groups.items())))


def observations(r):
    """(row, solved) for every parent and child score in the run's trace."""
    out = []
    for t in r["trace"]:
        if t[2] is None:
            continue
        for i, o, nw in zip(t[1], t[2], t[3] if t[3] is not None else [None] * len(t[1])):
            out.append((i, o >= 1))
            if nw is not None:
                out.append((i, nw >= 1))
    return out


def corr(a, b):
    m = ~(np.isnan(a) | np.isnan(b))
    if m.sum() < 3:
        return float('nan')
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d else float("nan")


cells = []   # per (iteration, row): class, parent solved, child solved
iters = []   # per proposed iteration
for (bench, n_train), rs in sorted(groups.items()):
    obs = [observations(r) for r in rs]
    num = np.zeros((len(rs), n_train))
    den = np.zeros((len(rs), n_train))
    for k, ob in enumerate(obs):
        for i, s in ob:
            num[k, i] += s
            den[k, i] += 1
    # same rows in every run? correlation of per-row solve rates between halves of the runs
    h = len(rs) // 2
    ra = num[:h].sum(0) / np.maximum(den[:h].sum(0), 1)
    rb = num[h:].sum(0) / np.maximum(den[h:].sum(0), 1)
    ok = (den[:h].sum(0) >= 4) & (den[h:].sum(0) >= 4)
    print(f"  {bench} {n_train}: per-row training solve rate, first half of the runs vs second half: correlation {corr(np.where(ok, ra, np.nan), np.where(ok, rb, np.nan)):.2f} over {int(ok.sum())} rows")
    for k, r in enumerate(rs):
        on, od = num.sum(0) - num[k], den.sum(0) - den[k]
        rate = np.where(od >= 6, on / np.maximum(od, 1), np.nan)
        S = r["S"]
        means = S.mean(1)
        pool = [0]
        for t in r["trace"]:
            p, ids, old, new, child = t
            acc = child is not None and 0 <= child < len(S)
            if old is not None and new is not None and p is not None and p < len(S):
                cls = []
                for i, o, nw in zip(ids, old, new):
                    c = "unknown" if np.isnan(rate[i]) else ("dead" if rate[i] <= 0.05 else ("hard" if rate[i] <= 0.5 else "easy"))
                    cls.append(c)
                    cells.append((id(r), bench, c, o >= 1, nw >= 1))
                fails = [c for c, o in zip(cls, old) if o < 1]
                best = means[pool].max()
                iters.append({"run": id(r), "bench": bench, "n_fail": len(fails), "n_dead": fails.count("dead"), "n_hard": fails.count("hard"),
                              "n_easy": fails.count("easy"), "n_unknown": fails.count("unknown"), "mb": len(ids), "pgap": float(best - means[p]),
                              "accepted": bool(acc), "improved": bool(acc and means[child] > means[p]), "newbest": bool(acc and means[child] > best),
                              "yield": float(max(0.0, means[child] - best)) if acc else 0.0})
            if acc and child not in pool:
                pool.append(child)
print(f"\nproposed iterations {len(iters)} in {len({x['run'] for x in iters})} runs; parent failures per iteration {np.mean([x['n_fail'] for x in iters]):.2f} of {np.mean([x['mb'] for x in iters]):.1f} rows\n")


def boot(sub, f, n=400, seed=0):
    by = defaultdict(list)
    for x in sub:
        by[x["run"] if isinstance(x, dict) else x[0]].append(x)
    keys = list(by)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        s = [x for k in rng.integers(0, len(keys), len(keys)) for x in by[keys[k]]]
        v = f(s)
        if v is not None:
            vals.append(v)
    return f(sub), float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


print("=== repair and break rates by training-row class (class from the other runs only) ===")
for c in ("dead", "hard", "easy", "unknown"):
    sub = [x for x in cells if x[2] == c]
    if not sub:
        continue
    rep = boot(sub, lambda s: (100 * np.mean([x[4] for x in s if not x[3]])) if any(not x[3] for x in s) else None)
    brk = boot(sub, lambda s: (100 * np.mean([not x[4] for x in s if x[3]])) if any(x[3] for x in s) else None)
    nf, npass = sum(1 for x in sub if not x[3]), sum(1 for x in sub if x[3])
    print(f"  {c:<8} share of minibatch rows {100 * len(sub) / len(cells):5.1f} %   parent fails on {100 * nf / len(sub):5.1f} %   "
          f"repair rate {rep[0]:5.1f} % [{rep[1]:4.1f}, {rep[2]:4.1f}] (n {nf})   break rate {brk[0]:5.1f} % [{brk[1]:4.1f}, {brk[2]:4.1f}] (n {npass})")
allf = [x for x in cells if not x[3]]
print(f"  share of all parent failures shown to the reflection model: dead {100 * np.mean([x[2] == 'dead' for x in allf]):.1f} %, hard {100 * np.mean([x[2] == 'hard' for x in allf]):.1f} %, easy {100 * np.mean([x[2] == 'easy' for x in allf]):.1f} %, unknown {100 * np.mean([x[2] == 'unknown' for x in allf]):.1f} %\n")


def rate(key):
    return lambda s: (100 * np.mean([x[key] for x in s])) if s else None


def line(title, sub, allit):
    if len(sub) < 30:
        print(f"  {title:<52} n {len(sub):>5}")
        return
    a, i, nb, y = boot(sub, rate("accepted")), boot(sub, rate("improved")), boot(sub, rate("newbest")), boot(sub, rate("yield"))
    print(f"  {title:<52} n {len(sub):>5} ({100 * len(sub) / len(allit):4.1f} %)  accepted {a[0]:5.1f} % [{a[1]:4.1f}, {a[2]:4.1f}]  improved {i[0]:5.1f} % [{i[1]:4.1f}, {i[2]:4.1f}]  new best {nb[0]:4.1f} % [{nb[1]:4.1f}, {nb[2]:4.1f}]  yield {y[0]:.3f} pp [{y[1]:.3f}, {y[2]:.3f}]")


def block(sub, title):
    print(f"--- {title}: {len(sub)} proposed iterations in {len({x['run'] for x in sub})} runs ---")
    known = [x for x in sub if x["n_unknown"] == 0]
    line("all proposed iterations", sub, sub)
    line("every failure on a dead row", [x for x in known if x["n_dead"] == x["n_fail"]], sub)
    line("every failure on an easy row", [x for x in known if x["n_easy"] == x["n_fail"]], sub)
    line(">= 1 failure on a hard row", [x for x in known if x["n_hard"] >= 1], sub)
    line(">= 1 hard, no dead", [x for x in known if x["n_hard"] >= 1 and x["n_dead"] == 0], sub)
    line("no failure on a hard row", [x for x in known if x["n_hard"] == 0], sub)

    def diff(key, a, b):
        def f(s):
            xa, xb = [x[key] for x in s if a(x)], [x[key] for x in s if b(x)]
            return 100 * (np.mean(xa) - np.mean(xb)) if xa and xb else None
        return f
    for key in ("accepted", "improved", "newbest", "yield"):
        d = boot(known, diff(key, lambda x: x["n_dead"] == x["n_fail"], lambda x: x["n_dead"] < x["n_fail"]))
        print(f"    contrast (every failure dead) - (some failure not dead), {key}: {d[0]:+.2f} pp [{d[1]:+.2f}, {d[2]:+.2f}]")
    # the same contrast inside strata of (benchmark, number of failures, parent is the current best or not): a strong parent
    # fails mostly on dead rows AND is harder to improve, so the raw contrast is confounded by parent strength
    def strat(key):
        def f(s):
            cells_ = defaultdict(lambda: [[], []])
            for x in s:
                cells_[(x["bench"], x["n_fail"], x["pgap"] <= 1e-9)][0 if x["n_dead"] == x["n_fail"] else 1].append(x[key])
            num = den = 0.0
            for a, b in cells_.values():
                if a and b:
                    w = len(a) * len(b) / (len(a) + len(b))
                    num += w * (np.mean(a) - np.mean(b))
                    den += w
            return 100 * num / den if den else None
        return f
    for key in ("accepted", "improved", "newbest", "yield"):
        d = boot(known, strat(key))
        print(f"    stratified by benchmark x number of failures x parent-is-current-best, {key}: {d[0]:+.2f} pp [{d[1]:+.2f}, {d[2]:+.2f}]")
    tot = sum(x["yield"] for x in sub)
    od = [x for x in known if x["n_dead"] == x["n_fail"]]
    if tot > 0 and od:
        print(f"    skipping the reflection when every failure is dead: saves {100 * len(od) / len(sub):.1f} % of the proposals, loses {100 * sum(x['yield'] for x in od) / tot:.1f} % of the total yield and {100 * sum(x['accepted'] for x in od) / max(1, sum(x['accepted'] for x in sub)):.1f} % of the kept children")
    print()


block(iters, "all benchmarks")
for b in sorted({x["bench"] for x in iters}):
    sub = [x for x in iters if x["bench"] == b]
    if len(sub) >= 200:
        block(sub, b)
