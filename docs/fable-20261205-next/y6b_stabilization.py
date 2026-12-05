"""Y6b: where does the optimizer's net gain sit, by how reliably the SEED program already solves the row?
No model call. Data: the six xm fate runs per task (same seed program, six independent seed reads; six best programs).

Rows are binned by the seed's pass count over its six reads: 0/6 (never), 1-2/6, 3-5/6, 6/6 (always).
  gain share   share of the net gain  mean(best) - mean(seed)  that falls in the bin
  maj-3 / maj-5 plug-in: the pass rate a pass/fail majority vote over 3 or 5 seed reads would reach, from the row's
  observed seed pass rate (plug-in estimate from six reads; a lower bound on answer-level plurality voting, which can
  also win when the wrong answers disagree with each other)
Bootstrap over rows for the gain shares.
"""
import json
from math import comb
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
fates_all = json.loads((REPO / "experiments/screens/data/gepa_fates.json").read_text(encoding="utf-8"))["fates"]
rng = np.random.default_rng(0)


def maj(p, k):
    return sum(comb(k, j) * p ** j * (1 - p) ** (k - j) for j in range(k // 2 + 1, k + 1))


for ds in ("hotpot", "hover", "ifbench"):
    runs = fates_all[ds]
    ids = sorted(int(k) for k in runs[0]["seed"])
    S = np.array([[run["seed"][str(i)] >= 1.0 for i in ids] for run in runs], float)
    B = np.array([[run["best"][str(i)] >= 1.0 for i in ids] for run in runs], float)
    K, n = S.shape
    cnt = S.sum(0)
    p, b = S.mean(0), B.mean(0)
    bins = [("seed never (0/6)", cnt == 0), ("seed 1-2 of 6", (cnt >= 1) & (cnt <= 2)),
            ("seed 3-5 of 6", (cnt >= 3) & (cnt <= 5)), ("seed always (6/6)", cnt == 6)]
    tot = (b - p).sum()
    print(f"\n=== {ds}: seed {100 * p.mean():.1f} % -> best {100 * b.mean():.1f} % (net {100 * (b - p).mean():+.1f} pp); "
          f"pass/fail majority vote of the seed, plug-in: maj-3 {100 * np.mean([maj(x, 3) for x in p]):.1f} %, maj-5 "
          f"{100 * np.mean([maj(x, 5) for x in p]):.1f} %; rows the seed solves at least once in six reads: "
          f"{100 * (cnt > 0).mean():.1f} %")
    idxs = [rng.integers(0, n, n) for _ in range(2000)]
    for name, mk in bins:
        sh = (b - p)[mk].sum() / tot
        bs = [((b - p)[i][mk[i]].sum() / (b - p)[i].sum()) for i in idxs]
        print(f"   {name:<18} rows {int(mk.sum()):>4} ({100 * mk.mean():4.1f} %)  seed {100 * p[mk].mean():5.1f} %  best "
              f"{100 * b[mk].mean():5.1f} %  share of the net gain {100 * sh:5.1f} % "
              f"[{100 * np.quantile(bs, .025):.1f}, {100 * np.quantile(bs, .975):.1f}]")
    fl = (cnt > 0) & (cnt < 6)
    print(f"   flaky for the seed (1-5 of 6): {int(fl.sum())} rows = {100 * fl.mean():.1f} % of rows, "
          f"{100 * (b - p)[fl].sum() / tot:.1f} % of the net gain; never-solved by the seed but solved by >= 1 best "
          f"program: {int(((cnt == 0) & (B.sum(0) > 0)).sum())} of {int((cnt == 0).sum())}")

print("\n=== seed-read disagreement between two fate runs: same stand (glm/ or luna/) vs across stands")
for ds, runs in fates_all.items():
    names = [r["run"] for r in runs]
    ids = sorted(runs[0]["seed"], key=int)
    S = np.array([[r["seed"][i] >= 1 for i in ids] for r in runs])
    w, a = [], []
    for x in range(len(runs)):
        for y in range(x + 1, len(runs)):
            (w if names[x].split("/")[0] == names[y].split("/")[0] else a).append(float((S[x] != S[y]).mean()))
    print(f"   {ds}: within a stand {np.mean(w):.3f} (n {len(w)}), across stands {np.mean(a):.3f} (n {len(a)})")

print("\n=== bootstrap interval of the seed-flaky share of the net gain, and of the net gain itself (rows resampled)")
for ds in ("hotpot", "hover", "ifbench"):
    runs = fates_all[ds]
    ids = sorted(int(k) for k in runs[0]["seed"])
    S = np.array([[run["seed"][str(i)] >= 1.0 for i in ids] for run in runs], float)
    B = np.array([[run["best"][str(i)] >= 1.0 for i in ids] for run in runs], float)
    cnt, d = S.sum(0), B.mean(0) - S.mean(0)
    fl = (cnt > 0) & (cnt < 6)
    bs, gs = [], []
    for _ in range(4000):
        i = rng.integers(0, len(ids), len(ids))
        bs.append(d[i][fl[i]].sum() / d[i].sum())
        gs.append(d[i].mean())
    print(f"   {ds}: flaky share {100 * d[fl].sum() / d.sum():.1f} % [{100 * np.quantile(bs, .025):.1f}, "
          f"{100 * np.quantile(bs, .975):.1f}]; net gain {100 * d.mean():+.1f} pp [{100 * np.quantile(gs, .025):+.1f}, "
          f"{100 * np.quantile(gs, .975):+.1f}]")
    # the same at a small-task size: 60 rows, 4 seed reads (what node S1 will have)
    sub = []
    for _ in range(2000):
        i = rng.integers(0, len(ids), 60)
        r = rng.choice(6, 4, replace=False)
        c4 = S[r][:, i].sum(0)
        d4 = B[r][:, i].mean(0) - S[r][:, i].mean(0)
        f4 = (c4 > 0) & (c4 < 4)
        if d4.sum() > 0:
            sub.append(d4[f4].sum() / d4.sum())
    print(f"      at 60 rows and 4 reads per program: flaky share median {100 * np.median(sub):.0f} %, 95 % of draws in "
          f"[{100 * np.quantile(sub, .025):.0f}, {100 * np.quantile(sub, .975):.0f}]; P(share > 40 %) = "
          f"{np.mean(np.array(sub) > 0.4):.2f}")
