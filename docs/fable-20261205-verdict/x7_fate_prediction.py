"""X7: how well does the carried map predict the FATE of a failure - and how does that compare with what a
failure-mode label predicts?

Unit (as in G6): a validation row the run's seed program fails; outcome: the run's best program solves it.
Predictor: the row's solve rate among the candidates of the OTHER saved GLM runs of the task (leave-one-run-out),
i.e. what a carried TaskMap knows before the run starts. Statistics:
  AUC of the rate; epsilon^2 of the outcome on the 3 classes dead / hard / easy (same formula as sigscreen.py, so it
  is comparable with G6's epsilon^2 of the hand signatures and of the LM-induced modes);
  second unit: rows the leader at 25 % of the budget fails; outcome: the final best solves it.
Bootstrap over rows (clustered). No model call.
"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "fable-20261204" / "replays"))
from fmlib import server_states
meta = json.loads((H.parent / "fable-20261204" / "data" / "run_meta.json").read_text())
runs = []
for r in server_states():
    m = meta.get(r["name"], {})
    w = m.get("w", "glm-5.3-flash" if r["name"].startswith("loop/") else "?")
    if "glm" not in w or np.isnan(r["S"]).any() or len(r["S"]) < 8: continue
    if "agent" in r["name"] or "rider" in r["name"]: continue
    runs.append(r)
by = defaultdict(list)
for r in runs: by[(r["bench"], r["S"].shape[1])].append(r)
by = {k: v for k, v in by.items() if len(v) >= 3}

def auc(score, y):
    score, y = np.asarray(score, float), np.asarray(y, bool)
    if y.all() or (~y).all(): return float("nan")
    order = np.argsort(score, kind="mergesort"); ranks = np.empty(len(score)); 
    s_sorted = score[order]; i = 0
    while i < len(score):
        j = i
        while j + 1 < len(score) and s_sorted[j + 1] == s_sorted[i]: j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    n1, n0 = y.sum(), (~y).sum()
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def eps2(groups, y):
    y = np.asarray(y, float); tot = ((y - y.mean()) ** 2).sum()
    if tot == 0: return float("nan")
    labs = sorted(set(groups)); k = len(labs); n = len(y)
    if k < 2 or n <= k: return 0.0
    g = np.asarray(groups)
    ssb = sum(((y[g == l].mean() - y.mean()) ** 2) * (g == l).sum() for l in labs)
    msw = (tot - ssb) / (n - k)
    return float((ssb - (k - 1) * msw) / tot)

def cls(r):
    return "dead" if r <= 0.05 else ("hard" if r <= 0.5 else "easy")

print(f"{'task':<11}{'runs':>5}{'unit':<34}{'pairs':>7}{'fixed':>8}{'AUC of the carried rate':>30}{'eps2 of dead/hard/easy':>30}")
rng = np.random.default_rng(0)
G6 = {"hotpotqa": (0.352, 0.123), "hover": (0.017, 0.004), "ifbench": (-0.018, -0.025)}
out = {}
for (bench, n), rs in sorted(by.items()):
    for unit in ("seed fails -> best solves", "leader@25% fails -> final best solves"):
        rows = []   # (row, rate, outcome)
        for k, r in enumerate(rs):
            S = (r["S"] >= 1).astype(float)
            P = np.concatenate([(x["S"] >= 1).astype(float) for j, x in enumerate(rs) if j != k], 0)
            rate = P.mean(0)
            means = r["S"].mean(1); best = int(np.argmax(means))
            if unit.startswith("seed"):
                base = 0
            else:
                early = [c for c in range(len(means)) if r["disc"][c] <= 0.25 * r["total"]] or [0]
                base = max(early, key=lambda c: means[c])
                if base == best: continue
            for i in np.where(S[base] < 1)[0]:
                rows.append((int(i), float(rate[i]), bool(S[best, i] >= 1)))
        if len(rows) < 30: continue
        ids = np.array([x[0] for x in rows]); sc = np.array([x[1] for x in rows]); y = np.array([x[2] for x in rows])
        a = auc(sc, y); e = eps2([cls(s) for s in sc], y)
        uniq = np.unique(ids); idx = {u: np.where(ids == u)[0] for u in uniq}; ba, be = [], []
        for _ in range(500):
            pick = np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))])
            ba.append(auc(sc[pick], y[pick])); be.append(eps2([cls(s) for s in sc[pick]], y[pick]))
        print(f"{bench:<11}{len(rs):>5}  {unit:<32}{len(rows):>7}{100*y.mean():>7.1f}%{f'{a:.3f} [{np.nanquantile(ba,.025):.3f}, {np.nanquantile(ba,.975):.3f}]':>30}{f'{e:.3f} [{np.nanquantile(be,.025):.3f}, {np.nanquantile(be,.975):.3f}]':>30}")
        if unit.startswith("seed"):
            out[bench] = e
            for c in ("dead", "hard", "easy"):
                m = np.array([cls(s) == c for s in sc])
                if m.sum(): print(f"{'':<18}{c:<5} rows-in-pairs {m.sum():>5}  best program solves {100*y[m].mean():5.1f} %")
print("\nG6 (run 921e2d43, SCREENS.md): epsilon^2 of the same outcome on a failure-mode partition, half-B failures, six saved runs")
for b, (h, l) in G6.items():
    print(f"  {b:<9} hand signatures {h:+.3f}   LM-induced executable modes {l:+.3f}   carried map classes (this replay) {out.get(b, float('nan')):+.3f}")
print("Not the same rows or runs as G6 (G6: 100 half-B base traces x six Luna/GLM stand runs; here: all 300 rows x the saved RIDER GLM runs),")
print("so read the comparison as an order of magnitude, not as a paired test.")
