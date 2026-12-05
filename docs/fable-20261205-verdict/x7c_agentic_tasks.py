"""X7c: the fate replay of X7 on the small tool-using / agentic tasks of the RIDER store, filters relaxed
(>= 2 saved GLM runs, any program form, >= 4 candidates). Same unit and outcome as X7: rows the run's seed program
fails -> the run's best program solves; predictor: solve rate among the candidates of the OTHER runs. No model call."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "fable-20261204" / "replays"))
from fmlib import server_states
meta = json.loads((H.parent / "fable-20261204" / "data" / "run_meta.json").read_text())
rng = np.random.default_rng(0)
def auc(score, y):
    score, y = np.asarray(score, float), np.asarray(y, bool)
    if len(y) == 0 or y.all() or (~y).all(): return float("nan")
    order = np.argsort(score, kind="mergesort"); ranks = np.empty(len(score)); s = score[order]; i = 0
    while i < len(score):
        j = i
        while j + 1 < len(score) and s[j + 1] == s[i]: j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    n1, n0 = y.sum(), (~y).sum()
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
groups = defaultdict(list)
for r in server_states():
    m = meta.get(r["name"], {}); w = m.get("w", "?")
    if "glm" not in w or np.isnan(r["S"]).any() or len(r["S"]) < 4: continue
    groups[(r["bench"], r["S"].shape[1])].append(r)
print(f"{'task':<10}{'rows':>5}{'runs':>5}{'pairs':>7}{'fixed':>8}{'AUC of the carried rate':>28}   dead / hard / easy pairs -> solved by the best program   run names")
for (bench, n), rs in sorted(groups.items()):
    if bench in ("hotpotqa", "hover", "ifbench", "fnxl", "aime", "livebench", "pupa") or len(rs) < 2: continue
    ids, sc, ys = [], [], []
    for k, r in enumerate(rs):
        S = (r["S"] >= 1).astype(float); best = int(np.argmax(r["S"].mean(1)))
        rate = np.concatenate([(x["S"] >= 1).astype(float) for j, x in enumerate(rs) if j != k], 0).mean(0)
        for i in np.where(S[0] < 1)[0]:
            ids.append(i); sc.append(rate[i]); ys.append(S[best, i] >= 1)
    ids, sc, ys = map(np.array, (ids, sc, ys))
    if len(ys) < 10: print(f"{bench:<10}{n:>5}{len(rs):>5}{len(ys):>7}  too few pairs"); continue
    uniq = np.unique(ids); idx = {u: np.where(ids == u)[0] for u in uniq}; b = []
    for _ in range(500):
        pick = np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))]); b.append(auc(sc[pick], ys[pick]))
    cl = np.where(sc <= 0.05, 0, np.where(sc <= 0.5, 1, 2))
    parts = " / ".join(f"{int((cl == c).sum())} -> {100*ys[cl == c].mean():.0f} %" if (cl == c).any() else "0" for c in range(3))
    print(f"{bench:<10}{n:>5}{len(rs):>5}{len(ys):>7}{100*ys.mean():>7.1f}%{f'{auc(sc, ys):.3f} [{np.nanquantile(b,.025):.3f}, {np.nanquantile(b,.975):.3f}]':>28}   {parts}   {[r['name'][:38] for r in rs]}")
