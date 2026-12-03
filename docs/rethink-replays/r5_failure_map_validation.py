"""R5. Does an item-level failure map make validation rows more informative than random rows?

The map costs nothing: it is the candidates x validation-items matrix GEPA already holds. For a new child, each row k
has (i) the parent's stored score y_k and (ii) the share q_k of EARLIER pool candidates that solve it. Rows where the
pool is unanimous (dead: nobody solves it; solved: everybody does) rarely change; contested rows carry the difference
between programs.

Part 1 (whole runs, every accepted child, causal: only candidates added before the child define the map)
  1a. how much of the child-vs-parent change sits in the top rows of each reading order;
  1b. error of predicting the child's final paired change from the first m rows (unread rows assumed unchanged);
  1c. one early-rejection rule ("cannot end above its own parent", normal bound at z = 2.33 on the unread rows) under
      each order: rows read, share stopped, wrong stops.
Part 2 (PS0-PS4 children): select the best of a parent's children on a probe of m rows taken from one random half of
  the 60 items, random rows vs map rows, and read the winner on the other half.
No model call.
"""

from __future__ import annotations

import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, OUT, boot_ci, complete, corr, fmt_ci, load, mean, ps_nodes, val_vec, whole_runs

Z = 2.326
res = {}


def orders_for(y, q, rng):
    """Reading orders over row ids. y: parent's stored scores, q: pool mean score of earlier candidates."""
    ids = list(y)
    rnd = ids[:]
    rng.shuffle(rnd)
    tie = {k: i for i, k in enumerate(rnd)}
    pf = sorted(ids, key=lambda k: (y[k] >= 1.0, tie[k]))  # parent-failed first
    pv = sorted(ids, key=lambda k: (-q[k] * (1 - q[k]), tie[k]))  # pool variance first

    def cls(k):  # contested fail, contested pass, dead fail, unanimous pass
        if y[k] < 1.0 and q[k] > y[k] + 1e-9:
            return 0
        if y[k] >= 1.0 and q[k] < 1.0 - 1e-9:
            return 1
        if y[k] < 1.0:
            return 2
        return 3
    mp = sorted(ids, key=lambda k: (cls(k), -q[k] * (1 - q[k]), tie[k]))
    return {"random": rnd, "parent-failed first": pf, "pool-variance first": pv, "map (contested first)": mp}, cls


# ---------------------------------------------------------------------------------------------------- Part 1
rng = random.Random(0)
recs = []
for stand, ds, arm, st in whole_runs():
    if not complete(stand, arm):
        continue
    n = len(st["prog_candidate_val_subscores"])
    vecs = [val_vec(st, i) for i in range(n)]
    for e in st["full_program_trace"]:
        c = e.get("new_program_idx")
        if c is None or c < 3:
            continue  # the map needs a few earlier candidates
        p = e["selected_program_candidate"]
        y, z = vecs[p], vecs[c]
        ids = sorted(y)
        q = {k: mean(vecs[j][k] for j in range(c)) for k in ids}
        d = {k: z[k] - y[k] for k in ids}
        recs.append(dict(stand=stand, ds=ds, arm=arm, y=y, z=z, q=q, d=d, n=len(ids), final=mean(d.values())))
print(f"Part 1: {len(recs)} accepted children with >= 3 earlier candidates (complete runs)")

for dsname in ("hotpot", "hover", "ifbench", "all"):
    sub = [r for r in recs if dsname == "all" or r["ds"] == dsname]
    if not sub:
        continue
    names = ["random", "parent-failed first", "pool-variance first", "map (contested first)"]
    mass = {o: defaultdict(list) for o in names}
    err = {o: defaultdict(list) for o in names}
    pol = {o: dict(rows=[], stopped=0, wrong=0, n=0) for o in names}
    clsshare = defaultdict(list)
    clsflip = defaultdict(lambda: [0, 0])
    for r in sub:
        n = r["n"]
        reps = 8  # average the random tie-breaks
        for _ in range(reps):
            od, cls = orders_for(r["y"], r["q"], rng)
            tot_abs = sum(abs(v) for v in r["d"].values()) or 1e-9
            for o in names:
                order = od[o]
                for frac in (0.25, 0.33, 0.5):
                    m = int(frac * n)
                    mass[o][frac].append(sum(abs(r["d"][k]) for k in order[:m]) / tot_abs)
                for frac in (0.25, 0.33, 0.5, 0.67):
                    m = int(frac * n)
                    err[o][frac].append((sum(r["d"][k] for k in order[m:]) / n) ** 2)
                # early rejection: stop when the child cannot end above its parent
                # per-row variance prior from the map: chance that a program like the pool differs from the parent
                var = {k: max(0.01, r["q"][k] * (1 - r["y"][k]) ** 2 + (1 - r["q"][k]) * r["y"][k] ** 2) for k in order}
                read, s, stopped = 0, 0.0, False
                rem_var = sum(var.values())
                for b in range(0, n, 25):
                    for k in order[b:b + 25]:
                        s += r["d"][k]
                        rem_var -= var[k]
                    read = min(n, b + 25)
                    if read < n and s / n + Z * math.sqrt(max(0.0, rem_var)) / n < 0:
                        stopped = True
                        break
                pol[o]["rows"].append(read / n)
                pol[o]["stopped"] += stopped
                pol[o]["wrong"] += stopped and r["final"] > 0
                pol[o]["n"] += 1
        od, cls = orders_for(r["y"], r["q"], rng)
        cnt = defaultdict(int)
        for k in r["y"]:
            cnt[cls(k)] += 1
            clsflip[cls(k)][0] += 1
            clsflip[cls(k)][1] += r["d"][k] != 0
        for c_ in range(4):
            clsshare[c_].append(cnt[c_] / r["n"])
    lab = {0: "contested fail (parent fails, an earlier candidate solves)", 1: "contested pass (parent solves, an earlier candidate fails)",
           2: "dead fail (parent fails, nobody solved it yet)", 3: "unanimous pass"}
    print(f"\n  {dsname}: {len(sub)} children")
    for c_ in range(4):
        print(f"    {lab[c_]:<62} {100 * mean(clsshare[c_]):5.1f} % of rows; child's score differs from the parent's on {100 * clsflip[c_][1] / max(1, clsflip[c_][0]):5.1f} % of them")
    for o in names:
        print(f"    {o:<24} change mass in first 25/33/50 % of rows: {100 * mean(mass[o][0.25]):.0f} / {100 * mean(mass[o][0.33]):.0f} / {100 * mean(mass[o][0.5]):.0f} %;"
              f"  rmse of the final change after 25/33/50/67 % of rows: {100 * math.sqrt(mean(err[o][0.25])):.2f} / {100 * math.sqrt(mean(err[o][0.33])):.2f} / {100 * math.sqrt(mean(err[o][0.5])):.2f} / {100 * math.sqrt(mean(err[o][0.67])):.2f} pp;"
              f"  early rejection: rows read {100 * mean(pol[o]['rows']):.1f} %, stopped {100 * pol[o]['stopped'] / pol[o]['n']:.1f} %, wrong stops {100 * pol[o]['wrong'] / pol[o]['n']:.2f} %")
        res[f"1/{dsname}/{o}"] = dict(mass50=mean(mass[o][0.5]), mass33=mean(mass[o][0.33]), rmse33=math.sqrt(mean(err[o][0.33])), rmse50=math.sqrt(mean(err[o][0.5])),
                                      rows=mean(pol[o]["rows"]), stopped=pol[o]["stopped"] / pol[o]["n"], wrong=pol[o]["wrong"] / pol[o]["n"])
    worse = sum(1 for r in sub if r["final"] <= 0) / len(sub)
    print(f"    (children not better than their parent: {100 * worse:.0f} %: the most any rule of this kind can stop)")

# ---------------------------------------------------------------------------------------------------- Part 2
print("\nPart 2: best child of a parent chosen on a probe of m rows from one random half (30), read on the other half (PS0-PS4)")
pool = {}
for ds in ("hotpot", "ifbench"):
    st = load(DATA / "luna" / "runs" / ds / "gepa-s0" / "gepa" / "state.json")
    n = len(st["prog_candidate_val_subscores"])
    vecs = [val_vec(st, i) for i in range(n)]
    pool[ds] = (vecs, {k: mean(v[k] for v in vecs) for k in range(60)}, {k: sum((v[k] - mean(w[k] for w in vecs)) ** 2 for v in vecs) / n for k in range(60)})
rng = random.Random(2)
for ds in ("hotpot", "ifbench"):
    vecs, q, pvar = pool[ds]
    for m_probe in (6, 10, 15, 30):
        acc = defaultdict(list)
        cors = defaultdict(list)
        for node, d, muts, scores, cfg in ps_nodes():
            if d != ds or node == "PS5":
                continue
            ids = list(scores[next(iter(scores))])
            by_parent = defaultdict(list)
            for i, mm in enumerate(muts):
                by_parent[mm["parent"]].append(i)
            for p, idx in by_parent.items():
                par = [scores[f"P{p}"][k] for k in ids]
                ystored = vecs[p]  # the parent's own stored validation row scores (an independent evaluation)
                kids = [f"M{i}:{a}" for i in idx for a in muts[i]["children"]]
                kv = {k: [scores[k][j] for j in ids] for k in kids}
                per = defaultdict(list)
                for _ in range(40):
                    perm = list(range(60))
                    rng.shuffle(perm)
                    A, B = perm[:30], perm[30:]
                    truth = {k: mean(kv[k][j] for j in B) - mean(par[j] for j in B) for k in kids}
                    designs = {
                        "random rows": A[:m_probe],
                        "pool-variance rows": sorted(A, key=lambda j: -pvar[j])[:m_probe],
                        "parent-failed first": sorted(A, key=lambda j: (ystored[j] >= 1.0, -pvar[j]))[:m_probe],
                    }
                    for name, rows_ in designs.items():
                        stat = {k: mean(kv[k][j] for j in rows_) - mean(par[j] for j in rows_) for k in kids}
                        best = max(kids, key=lambda k: stat[k])
                        per[name].append(truth[best])
                        cc = corr([stat[k] for k in kids], [truth[k] for k in kids])
                        if cc == cc:
                            cors[name].append(cc)
                    per["no selection"].append(mean(truth.values()))
                for name, v in per.items():
                    acc[name].append(mean(v))
        print(f"  {ds:<8} m={m_probe:>2}: " + "; ".join(f"{k}: {fmt_ci(boot_ci(v, n=2000))}" for k, v in acc.items())
              + " | within-parent corr(probe, held-out): " + ", ".join(f"{k} {mean(v):.2f}" for k, v in cors.items()))
        res[f"2/{ds}/m{m_probe}"] = {k: boot_ci(v, n=2000) for k, v in acc.items()} | {f"corr {k}": mean(v) for k, v in cors.items()}

# (Training-item status against the gate is in r6_gate_selection_budget.py, section 1, with the current iteration
# left out; counting the child's own evaluation would make "dead" items fail the gate by construction.)
(OUT / "r5.json").write_text(json.dumps(res, indent=1))
