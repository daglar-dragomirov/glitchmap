"""Y3: what the history tier is made of, on the saved GLM GEPA runs of the RIDER store (the review's x7 / x7c data).
No model call.

1  gain accounting: of a run's net gain (best program minus seed program, regressions included), which share falls
   on dead / hard / easy rows (tier from the OTHER runs)? How large is each tier?
2  how much history the forecast needs: AUC of "seed fails -> best solves" when the rate is computed from only m
   candidates drawn at random from the other runs (m = 1, 2, 4, 8, 16, 32, all); and from the other runs' SEED rows
   only (reads of the unoptimized program; where the seed vectors of two runs are identical they are cached copies)
3  is the mapping rate -> P(fixed) the same across tasks (calibration bins)?
4  does the tier survive a change of serving provider (HotpotQA GLM runs grouped by provider in run_meta.json)?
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


groups = defaultdict(list)
for r in server_states():
    m = meta.get(r["name"], {})
    w = m.get("w", "glm-5.3-flash" if r["name"].startswith("loop/") else "?")
    if "glm" not in (w or "") or np.isnan(r["S"]).any() or len(r["S"]) < 4:
        continue
    if "agent" in r["name"] or "rider" in r["name"]:
        continue
    r["prov"] = m.get("p", "?")
    groups[(r["bench"], r["S"].shape[1])].append(r)
groups = {k: v for k, v in groups.items() if len(v) >= 2 and k[0] not in ("fnxl", "tau2")}


def tier_of(rate):
    return np.where(rate <= 0.05, 0, np.where(rate <= 0.5, 1, 2))


print("=== 1. gain accounting by tier (tier from the other runs; net gain = best - seed, regressions included)")
print(f"{'task':<10}{'runs':>5}{'rows':>5}   share of rows dead/hard/easy     share of NET gain dead/hard/easy    "
      f"P(best solves | seed fails) d/h/e     P(best fails | seed passes) d/h/e   seed -> best")
tot_rows = np.zeros(3)
tot_gain = np.zeros(3)
for (bench, n), rs in sorted(groups.items()):
    rows = np.zeros(3)
    gain = np.zeros(3)
    fx = np.zeros(3)
    fn = np.zeros(3)
    rg = np.zeros(3)
    rn = np.zeros(3)
    sm = bm = 0.0
    for k, r in enumerate(rs):
        S = (r["S"] >= 1).astype(float)
        best = int(np.argmax(r["S"].mean(1)))
        rate = np.concatenate([(x["S"] >= 1).astype(float) for j, x in enumerate(rs) if j != k], 0).mean(0)
        t = tier_of(rate)
        sm += S[0].mean()
        bm += S[best].mean()
        for c in range(3):
            mk = t == c
            rows[c] += mk.sum()
            gain[c] += (S[best][mk] - S[0][mk]).sum()
            fx[c] += ((S[0] < 1) & (S[best] >= 1) & mk).sum()
            fn[c] += ((S[0] < 1) & mk).sum()
            rg[c] += ((S[0] >= 1) & (S[best] < 1) & mk).sum()
            rn[c] += ((S[0] >= 1) & mk).sum()
    tot_rows += rows / rows.sum()
    tot_gain += gain / gain.sum() if gain.sum() else 0
    f = lambda a, b: " / ".join(f"{100 * x / y:5.1f}" if y else "    -" for x, y in zip(a, b))  # noqa: E731
    print(f"{bench:<10}{len(rs):>5}{n:>5}   {f(rows, [rows.sum()] * 3):<30}   {f(gain, [gain.sum()] * 3):<32}   "
          f"{f(fx, fn):<34}   {f(rg, rn):<30}   {100 * sm / len(rs):.1f} -> {100 * bm / len(rs):.1f}")
print(f"mean over tasks: rows {np.round(100 * tot_rows / len(groups), 1)}  net gain {np.round(100 * tot_gain / len(groups), 1)}")

print("\n=== 2. how much history the forecast needs (AUC of seed fails -> best solves; mean of 40 draws)")
ms = [1, 2, 4, 8, 16, 32]
print(f"{'task':<10}{'runs':>5}{'pairs':>7}" + "".join(f"{'m=' + str(m):>8}" for m in ms) + f"{'all':>8}{'cands':>7}"
      f"{'other seeds only':>18}{'seed copies?':>14}")
for (bench, n), rs in sorted(groups.items()):
    P = [(r["S"] >= 1).astype(float) for r in rs]
    units = []  # (run, row, y)
    for k, r in enumerate(rs):
        best = int(np.argmax(r["S"].mean(1)))
        for i in np.where(P[k][0] < 1)[0]:
            units.append((k, int(i), bool(P[k][best, i] >= 1)))
    y = np.array([u[2] for u in units])
    if len(units) < 10 or y.all() or (~y).all():
        continue
    others = {k: np.concatenate([P[j] for j in range(len(rs)) if j != k], 0) for k in range(len(rs))}
    res = []
    for m in ms:
        a = []
        for _ in range(40):
            pick = {k: others[k][rng.choice(len(others[k]), size=min(m, len(others[k])), replace=False)].mean(0)
                    for k in others}
            a.append(auc([pick[k][i] for k, i, _ in units], y))
        res.append(np.nanmean(a))
    full = auc([others[k].mean(0)[i] for k, i, _ in units], y)
    seeds = {k: np.stack([P[j][0] for j in range(len(rs)) if j != k]).mean(0) for k in range(len(rs))}
    a_seed = auc([seeds[k][i] for k, i, _ in units], y)
    dis = [float((P[a][0] != P[b][0]).mean()) for a in range(len(rs)) for b in range(a + 1, len(rs))]
    print(f"{bench:<10}{len(rs):>5}{len(units):>7}" + "".join(f"{v:>8.3f}" for v in res) + f"{full:>8.3f}"
          f"{int(np.mean([len(o) for o in others.values()])):>7}{a_seed:>18.3f}"
          f"{f'{min(dis):.2f}..{max(dis):.2f}':>14}")
print("('seed copies?' = share of rows on which two runs' seed vectors differ; 0.00 means the seed read was a cache hit)")

print("\n=== 3. calibration: P(best solves | seed fails) by bin of the history rate")
bins = [(-1, 0.0), (0.0, 0.05), (0.05, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0)]
print(f"{'task':<10}" + "".join(f"{f'({max(lo, 0):.2f},{hi:.2f}]':>18}" for lo, hi in bins))
for (bench, n), rs in sorted(groups.items()):
    sc, ys = [], []
    for k, r in enumerate(rs):
        S = (r["S"] >= 1).astype(float)
        best = int(np.argmax(r["S"].mean(1)))
        rate = np.concatenate([(x["S"] >= 1).astype(float) for j, x in enumerate(rs) if j != k], 0).mean(0)
        for i in np.where(S[0] < 1)[0]:
            sc.append(rate[i])
            ys.append(S[best, i] >= 1)
    sc, ys = np.array(sc), np.array(ys)
    cells = []
    for lo, hi in bins:
        mk = (sc > lo) & (sc <= hi)
        cells.append(f"{100 * ys[mk].mean():5.1f}% (n {mk.sum()})" if mk.any() else "-")
    print(f"{bench:<10}" + "".join(f"{c:>18}" for c in cells))

print("\n=== 4. serving provider: HotpotQA GLM runs by provider")
rs = groups[("hotpotqa", 300)]
by = defaultdict(list)
for r in rs:
    by[r["prov"]].append(r)
print({p: len(v) for p, v in by.items()})
provs = [p for p, v in by.items() if len(v) >= 2]
rate = {p: np.concatenate([(x["S"] >= 1).astype(float) for x in by[p]], 0).mean(0) for p in provs}
for a in provs:
    for b in provs:
        if a == b:
            continue
        sc, ys = [], []
        for r in by[b]:
            S = (r["S"] >= 1).astype(float)
            best = int(np.argmax(r["S"].mean(1)))
            for i in np.where(S[0] < 1)[0]:
                sc.append(rate[a][i])
                ys.append(S[best, i] >= 1)
        da = rate[a] <= 0.05
        print(f"   map from {a:<22} -> fates on {b:<22} AUC {auc(sc, ys):.3f} (pairs {len(ys)}); rows dead on {a}: "
              f"{int(da.sum())}, of them solved by >= 1 candidate on {b}: {int((rate[b][da] > 0).sum())}, "
              f"mean rate there {100 * rate[b][da].mean():.1f} %; corr of rates {np.corrcoef(rate[a], rate[b])[0, 1]:.3f}")
for bench in ("toolhop", "bfcl", "hover", "ifbench", "aime", "livebench", "pupa"):
    for (b, n), v in groups.items():
        if b == bench:
            print(f"   {bench}: providers of the saved GLM runs: {[x['prov'] for x in v]}")
