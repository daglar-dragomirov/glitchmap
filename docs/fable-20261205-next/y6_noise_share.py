"""Y6: how much of what a single-read comparison calls "fixed by the optimizer" is re-read noise - at whole-run level.
No model call. Data: the six xm fate runs per task (experiments/screens/data/gepa_fates.json), all 300 PARETO rows.
The six runs start from the same seed program and their seed reads are independent (y1, part E: they disagree on
8-19 % of rows), so another run's seed read is a plain re-read of the same program.

  apparent fix        seed_k fails the row, best_k solves it
  re-read fix (null)  seed_k fails the row, seed_j (j != k) solves it
  apparent regression seed_k solves, best_k fails;  null: seed_k solves, seed_j fails
Tier from the RIDER store (as N1). Bootstrap over rows.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "screens"))
import fatejudge as fj  # noqa: E402

fates_all = json.loads((REPO / "experiments/screens/data/gepa_fates.json").read_text(encoding="utf-8"))["fates"]
rng = np.random.default_rng(0)
for ds in ("hotpot", "hover", "ifbench"):
    runs = fates_all[ds]
    ids = sorted(int(k) for k in runs[0]["seed"])
    rates = fj.row_rates(ds)
    tier = np.array([{"dead": 0, "hard": 1, "easy": 2, "unknown": 3}[fj.cls(rates.get(i))] for i in ids])
    S = np.array([[run["seed"][str(i)] >= 1.0 for i in ids] for run in runs], float)  # runs x rows
    B = np.array([[run["best"][str(i)] >= 1.0 for i in ids] for run in runs], float)
    K, n = S.shape
    oth = (S.sum(0, keepdims=True) - S) / (K - 1)  # mean of the OTHER runs' seed reads, per (run, row)
    fail, ok = 1 - S, S
    # per-row sums over runs
    a_fix = (fail * B).sum(0)
    n_fix = (fail * oth).sum(0)
    n_fail = fail.sum(0)
    a_reg = (ok * (1 - B)).sum(0)
    n_reg = (ok * (1 - oth)).sum(0)
    n_ok = ok.sum(0)

    def stats(idx):
        out = {}
        for name, mk in (("all", np.ones(len(idx), bool)), ("dead", tier[idx] == 0), ("hard", tier[idx] == 1),
                         ("easy", tier[idx] == 2)):
            j = idx[mk]
            nf, nk = n_fail[j].sum(), n_ok[j].sum()
            out[name] = (a_fix[j].sum() / nf if nf else np.nan, n_fix[j].sum() / nf if nf else np.nan,
                         n_fix[j].sum() / a_fix[j].sum() if a_fix[j].sum() else np.nan,
                         a_reg[j].sum() / nk if nk else np.nan, n_reg[j].sum() / nk if nk else np.nan,
                         n_reg[j].sum() / a_reg[j].sum() if a_reg[j].sum() else np.nan, nf, nk)
        return out

    base = stats(np.arange(n))
    bs = [stats(rng.integers(0, n, n)) for _ in range(2000)]
    print(f"\n=== {ds}: {K} runs x {n} rows; seed {100 * S.mean():.1f} % -> best {100 * B.mean():.1f} % "
          f"(net gain {100 * (B.mean() - S.mean()):+.1f} pp)")
    print(f"{'tier':<6}{'seed-fail units':>16}{'best solves':>13}{'re-read solves':>16}{'optimizer share':>26}"
          f"{'re-read / apparent fixes':>34}   | {'seed-pass units':>15}{'best fails':>12}{'re-read fails':>15}"
          f"{'re-read / apparent regressions':>34}")
    for name in ("all", "dead", "hard", "easy"):
        b = base[name]

        def ci(f, name=name):
            v = np.array([f(x[name]) for x in bs], float)
            return f"[{np.nanquantile(v, .025):+.2f}, {np.nanquantile(v, .975):+.2f}]"

        print(f"{name:<6}{int(b[6]):>16}{100 * b[0]:>12.1f}%{100 * b[1]:>15.1f}%"
              f"{f'{100 * (b[0] - b[1]):+.1f} pp ' + ci(lambda t: 100 * (t[0] - t[1])):>26}"
              f"{f'{b[2]:.2f} ' + ci(lambda t: t[2]):>34}   | {int(b[7]):>15}{100 * b[3]:>11.1f}%{100 * b[4]:>14.1f}%"
              f"{f'{b[5]:.2f} ' + ci(lambda t: t[5]):>34}")
    # row labels a taxonomy would be built on: how many "fixed" rows of one run are noise?
    print(f"   rows by tier: dead {int((tier == 0).sum())}, hard {int((tier == 1).sum())}, easy {int((tier == 2).sum())}, "
          f"unknown {int((tier == 3).sum())}")
