"""X7b: three properties a 'fate' axis needs before it can be called a taxonomy axis. No model call.

 1. COLD START. No earlier run of the task: is the fate of a failure predictable from the run's own first quarter?
    unit: rows the leader at 25 % of the budget fails; outcome: the final best program solves the row;
    predictor A: solve rate among the candidates this run has validated by 25 % of its budget (in-run map);
    predictor B: carried rate from the other runs (as in X7), on the same pairs.
 2. RELIABILITY. Split the saved runs of a task in two halves; class of each row (dead / hard / easy) from each half;
    Cohen kappa between the halves, all splits (or 200 random ones).
 3. TRANSFER ACROSS TASK MODELS. Carried rate from GLM 5.3 Flash runs -> fate in qwen3-14b runs of the same task
    (and the reverse). Row alignment is checked by the correlation of per-row rates.
"""
import itertools, json, sys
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

def boot_auc(ids, sc, y, n=500):
    uniq = np.unique(ids); idx = {u: np.where(ids == u)[0] for u in uniq}; out = []
    for _ in range(n):
        pick = np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))]); out.append(auc(sc[pick], y[pick]))
    return np.nanquantile(out, .025), np.nanquantile(out, .975)

def cls(r): return 0 if r <= 0.05 else (1 if r <= 0.5 else 2)

def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b); po = (a == b).mean()
    pe = sum((a == k).mean() * (b == k).mean() for k in range(3))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")

groups = defaultdict(list)
for r in server_states():
    m = meta.get(r["name"], {}); w = m.get("w", "glm-5.3-flash" if r["name"].startswith("loop/") else "?")
    if np.isnan(r["S"]).any() or len(r["S"]) < 8 or "agent" in r["name"] or "rider" in r["name"]: continue
    groups[(r["bench"], r["S"].shape[1], "glm" if "glm" in w else w)].append(r)

print("=== 1. cold start: the run's own first quarter vs the carried map (rows the leader at 25 % fails -> final best solves) ===")
print(f"{'task':<10}{'runs':>5}{'pairs':>7}{'fixed':>8}{'in-run map, AUC':>26}{'carried map, AUC':>26}{'in-run candidates (median)':>28}")
for (bench, n, w), rs in sorted(groups.items()):
    if w != "glm" or len(rs) < 3: continue
    ids, a_sc, b_sc, ys, ks = [], [], [], [], []
    for k, r in enumerate(rs):
        S = (r["S"] >= 1).astype(float); means = r["S"].mean(1); best = int(np.argmax(means))
        early = [c for c in range(len(means)) if r["disc"][c] <= 0.25 * r["total"]] or [0]
        base = max(early, key=lambda c: means[c])
        if base == best or len(early) < 3: continue
        inrun = S[early].mean(0)
        carried = np.concatenate([(x["S"] >= 1).astype(float) for j, x in enumerate(rs) if j != k], 0).mean(0)
        ks.append(len(early))
        for i in np.where(S[base] < 1)[0]:
            ids.append(i); a_sc.append(inrun[i]); b_sc.append(carried[i]); ys.append(S[best, i] >= 1)
    if len(ys) < 30: continue
    ids, a_sc, b_sc, ys = map(np.array, (ids, a_sc, b_sc, ys))
    la, ha = boot_auc(ids, a_sc, ys); lb, hb = boot_auc(ids, b_sc, ys)
    print(f"{bench:<10}{len(rs):>5}{len(ys):>7}{100*ys.mean():>7.1f}%{f'{auc(a_sc, ys):.3f} [{la:.3f}, {ha:.3f}]':>26}{f'{auc(b_sc, ys):.3f} [{lb:.3f}, {hb:.3f}]':>26}{int(np.median(ks)):>28}")

print("\n=== 2. reliability of the class of a row (dead <= 5 %, hard 5-50 %, easy > 50 %) between two disjoint halves of the saved GLM runs ===")
print(f"{'task':<10}{'runs':>5}{'splits':>8}{'Cohen kappa (mean, min..max)':>34}{'exact agreement':>18}{'dead in one half, easy in the other':>38}{'corr of rates':>15}")
for (bench, n, w), rs in sorted(groups.items()):
    if w != "glm" or len(rs) < 4: continue
    K = len(rs); half = K // 2
    combos = list(itertools.combinations(range(K), half))
    if len(combos) > 200: combos = [combos[i] for i in rng.choice(len(combos), 200, replace=False)]
    ks, ag, ex, cr = [], [], [], []
    for c in combos:
        A = np.concatenate([(rs[i]["S"] >= 1).astype(float) for i in c], 0).mean(0)
        B = np.concatenate([(rs[i]["S"] >= 1).astype(float) for i in range(K) if i not in c], 0).mean(0)
        ca, cb = np.array([cls(x) for x in A]), np.array([cls(x) for x in B])
        ks.append(kappa(ca, cb)); ag.append((ca == cb).mean()); ex.append((abs(ca - cb) == 2).mean()); cr.append(np.corrcoef(A, B)[0, 1])
    print(f"{bench:<10}{K:>5}{len(combos):>8}{f'{np.mean(ks):.3f} ({np.min(ks):.3f}..{np.max(ks):.3f})':>34}{100*np.mean(ag):>17.1f}%{100*np.mean(ex):>37.2f}%{np.mean(cr):>15.3f}")

print("\n=== 3. transfer across task models: carried rate from model X's runs -> fate of the failures in model Y's runs ===")
print(f"{'task':<10}{'map from':<12}{'fates in':<12}{'runs':>5}{'pairs':>7}{'fixed':>8}{'AUC':>26}{'corr of per-row rates':>24}")
for bench in sorted({k[0] for k in groups}):
    ws = [k for k in groups if k[0] == bench and len(groups[k]) >= 3]
    for src in ws:
        for dst in ws:
            if src == dst or src[1] != dst[1]: continue
            P = np.concatenate([(x["S"] >= 1).astype(float) for x in groups[src]], 0).mean(0)
            Q = np.concatenate([(x["S"] >= 1).astype(float) for x in groups[dst]], 0).mean(0)
            ids, sc, ys = [], [], []
            for r in groups[dst]:
                S = (r["S"] >= 1).astype(float); best = int(np.argmax(r["S"].mean(1)))
                for i in np.where(S[0] < 1)[0]:
                    ids.append(i); sc.append(P[i]); ys.append(S[best, i] >= 1)
            ids, sc, ys = map(np.array, (ids, sc, ys)); lo, hi = boot_auc(ids, sc, ys)
            print(f"{bench:<10}{src[2]:<12}{dst[2]:<12}{len(groups[dst]):>5}{len(ys):>7}{100*ys.mean():>7.1f}%{f'{auc(sc, ys):.3f} [{lo:.3f}, {hi:.3f}]':>26}{np.corrcoef(P, Q)[0, 1]:>24.3f}")
            # rows dead for src: how often solved by dst candidates
            dead = P <= 0.05
            print(f"{'':<10}rows dead for {src[2]}: {int(dead.sum())}; of them solved by >= 1 {dst[2]} candidate: {int((np.concatenate([(x['S'] >= 1) for x in groups[dst]], 0)[:, dead].any(0)).sum())}; mean {dst[2]} rate on them {100*Q[dead].mean():.1f} %")
