"""Y3b: the one-model and one-provider questions, as far as the saved runs answer them. No model call.

1  fate inside a second task model: qwen3-14b runs of HotpotQA and IFBench (map and fates both from qwen runs,
   leave-one-run-out), next to GLM on the same tasks
2  serving provider: for every task whose saved GLM runs span more than one provider, the map built on one provider
   against the fates on another; survival of the dead tier
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "fable-20261204" / "replays"))
from fmlib import server_states  # noqa: E402

meta = json.loads((H.parent / "fable-20261204" / "data" / "run_meta.json").read_text())
rng = np.random.default_rng(0)


def auc(score, y):
    score, y = np.asarray(score, float), np.asarray(y, bool)
    if len(y) == 0 or y.all() or (~y).all():
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    s = score[order]
    i = 0
    while i < len(score):
        j = i
        while j + 1 < len(score) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1, n0 = y.sum(), (~y).sum()
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def eps2(groups, y):
    y = np.asarray(y, float)
    tot = ((y - y.mean()) ** 2).sum()
    labs = sorted(set(groups))
    k, n = len(labs), len(y)
    if tot == 0 or k < 2 or n <= k:
        return 0.0
    g = np.asarray(groups)
    ssb = sum(((y[g == lab].mean() - y.mean()) ** 2) * (g == lab).sum() for lab in labs)
    return float((ssb - (k - 1) * (tot - ssb) / (n - k)) / tot)


def cls(r):
    return "dead" if r <= 0.05 else ("hard" if r <= 0.5 else "easy")


runs = defaultdict(list)
for r in server_states():
    m = meta.get(r["name"], {})
    w = m.get("w", "glm-5.3-flash" if r["name"].startswith("loop/") else "?")
    if np.isnan(r["S"]).any() or len(r["S"]) < 4 or "agent" in r["name"] or "rider" in r["name"]:
        continue
    r["prov"] = m.get("p", "?")
    r["w"] = w
    runs[(r["bench"], r["S"].shape[1], w)].append(r)


def loro(rs, label):
    ids, sc, ys = [], [], []
    for k, r in enumerate(rs):
        S = (r["S"] >= 1).astype(float)
        best = int(np.argmax(r["S"].mean(1)))
        rate = np.concatenate([(x["S"] >= 1).astype(float) for j, x in enumerate(rs) if j != k], 0).mean(0)
        for i in np.where(S[0] < 1)[0]:
            ids.append(i)
            sc.append(rate[i])
            ys.append(S[best, i] >= 1)
    ids, sc, ys = map(np.array, (ids, sc, ys))
    uniq = np.unique(ids)
    idx = {u: np.where(ids == u)[0] for u in uniq}
    ba, be = [], []
    for _ in range(500):
        pick = np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))])
        ba.append(auc(sc[pick], ys[pick]))
        be.append(eps2([cls(s) for s in sc[pick]], ys[pick]))
    e = eps2([cls(s) for s in sc], ys)
    parts = " / ".join(
        f"{c} {int(sum(cls(s) == c for s in sc))} -> {100 * ys[[cls(s) == c for s in sc]].mean():.0f}%"
        if any(cls(s) == c for s in sc) else f"{c} 0" for c in ("dead", "hard", "easy"))
    print(f"   {label:<34} runs {len(rs):>2} pairs {len(ys):>5} fixed {100 * ys.mean():5.1f}%  AUC {auc(sc, ys):.3f} "
          f"[{np.nanquantile(ba, .025):.3f}, {np.nanquantile(ba, .975):.3f}]  eps2 tier {e:.3f} "
          f"[{np.nanquantile(be, .025):.3f}, {np.nanquantile(be, .975):.3f}]   {parts}")


print("=== 1. fate inside one task model (map and fates from the same model's runs, leave-one-run-out)")
for (bench, n, w), rs in sorted(runs.items(), key=str):
    if bench in ("hotpotqa", "ifbench") and len(rs) >= 3:
        loro(rs, f"{bench} / {w}")

print("\n=== 2. serving provider (GLM): map from provider A -> fates on provider B")
for (bench, n, w), rs in sorted(runs.items(), key=str):
    if "glm" not in (w or ""):
        continue
    by = defaultdict(list)
    for r in rs:
        by[r["prov"]].append(r)
    if len(by) < 2:
        continue
    print(f"{bench} ({n} rows): " + ", ".join(f"{p}: {len(v)} runs" for p, v in by.items()))
    rate = {p: np.concatenate([(x["S"] >= 1).astype(float) for x in v], 0).mean(0) for p, v in by.items()}
    nobs = {p: sum(len(x["S"]) for x in v) for p, v in by.items()}
    for a in by:
        for b in by:
            if a == b or a == "?" or b == "?" or nobs[a] < 8:
                continue
            sc, ys = [], []
            for r in by[b]:
                S = (r["S"] >= 1).astype(float)
                best = int(np.argmax(r["S"].mean(1)))
                for i in np.where(S[0] < 1)[0]:
                    sc.append(rate[a][i])
                    ys.append(S[best, i] >= 1)
            da = rate[a] <= 0.05
            print(f"   map {a:<20} ({nobs[a]:>3} cand) -> fates on {b:<20} AUC {auc(sc, ys):.3f} (pairs {len(ys)}); "
                  f"dead on A: {int(da.sum())}, solved by >= 1 candidate on B: {int((rate[b][da] > 0).sum())} "
                  f"(mean rate on B {100 * rate[b][da].mean():.1f}%, B has {nobs[b]} cand); corr of rates "
                  f"{np.corrcoef(rate[a], rate[b])[0, 1]:.3f}")
