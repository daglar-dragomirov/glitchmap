"""E11: a map carried from earlier runs.  Does the second run on a task need to learn the rows again?

For a run R of benchmark B the validation rows are classed from the OTHER runs of B with the same task model
(leave-one-run-out, pooled solve rate of all their candidates):
    dead <= 5 %      settled >= 95 %      contested otherwise
Portable policy, from the very first proposal (only the seed is read in full; no warm-up of three full reads):
    read every contested row + a random audit of the other rows; unread rows = the parent's (estimated) value,
    shifted by the positive-part James-Stein shrunk mean audit residual.
Compared at the same number of rows per candidate with
    in-run map      rows by pool variance inside the run (3 full warm reads) + audit, same JS shift (harness.Replay)
    raw subset      mean of the same number of random rows (analytic)
Error is against each candidate's one realised full read; candidates 3.. are scored for all policies.

Run: python e11_portable_map.py > ../out/e11_portable_map.txt
"""
import json
import math

import numpy as np
from fmlib import H, server_states
from harness import Replay, metrics

meta = json.loads((H / "data" / "run_meta.json").read_text())
allr = [r for r in server_states() if not r["name"].startswith("loop/")]
allr = [r for r in allr if len(r["S"]) >= 8 and not np.isnan(r["S"]).any()]
AUDIT = 0.15
DRAWS = 5


def model(r):
    return (meta.get(r["name"]) or {}).get("w", "glm-5.3-flash")


def portable(r, cls_contested, rng):
    S = np.clip(r["S"], 0, 1)
    K, n = S.shape
    est = np.zeros((K, n))
    est[0] = S[0]
    rest = np.where(~cls_contested)[0]
    a = max(2, round(AUDIT * len(rest)))
    errs, rows = [], []
    for c in range(1, K):
        p = r["parents"][c]
        p = 0 if p is None or p >= c else p
        aud = rng.choice(rest, size=min(a, len(rest)), replace=False) if len(rest) else np.array([], dtype=int)
        read = np.zeros(n, dtype=bool)
        read[cls_contested] = True
        read[aud] = True
        base = est[p]
        res = S[c, aud] - base[aud]
        rbar = res.mean() if len(aud) else 0.0
        s2 = res.var(ddof=1) / len(aud) if len(aud) > 1 else 0.0
        lam = max(0.0, 1.0 - s2 / (rbar * rbar)) if rbar != 0 else 0.0
        vec = np.where(read, S[c], np.clip(base + lam * rbar, 0, 1))
        est[c] = vec
        rows.append(read.mean())
        if c >= 3:
            errs.append(vec.mean() - S[c].mean())
    return np.array(errs), float(np.mean(rows))


tot = {"portable": [0.0, 0], "inrun": [0.0, 0], "raw": [0.0, 0]}
for bench in ("hotpotqa", "hover", "ifbench", "livebench", "pupa"):
    for mdl in sorted({model(r) for r in allr if r["bench"] == bench}):
        sub = [r for r in allr if r["bench"] == bench and model(r) == mdl]
        if len(sub) < 3:
            continue
        n = sub[0]["n_val"]
        sub = [r for r in sub if r["n_val"] == n]
        if len(sub) < 3:
            continue
        acc = {"portable": [0.0, 0, 0.0], "inrun": [0.0, 0, 0.0], "raw": [0.0, 0]}
        shares, warm_cost = [], []
        for k, r in enumerate(sub):
            other = np.vstack([np.clip(x["S"], 0, 1) >= 1 for j, x in enumerate(sub) if j != k]).mean(0)
            cont = (other > 0.05) & (other < 0.95)
            f = cont.mean()
            for d in range(DRAWS):
                e, rows = portable(r, cont, np.random.default_rng(100 * d + k))
                acc["portable"][0] += float((e ** 2).sum())
                acc["portable"][1] += len(e)
                acc["portable"][2] += float(e.sum())
                m = metrics(Replay(r, planner="var", estimator="parent", shift="js", top=f, audit=AUDIT, seed=1000 * d + 7).run())
                if m:
                    acc["inrun"][0] += m["se"]
                    acc["inrun"][1] += m["n_late"]
                    acc["inrun"][2] += m["sum_err"]
            share = f + AUDIT * (1 - f)
            shares.append(share)
            S = np.clip(r["S"], 0, 1)
            mrows = max(2, round(share * n))
            for c in range(3, len(S)):
                acc["raw"][0] += S[c].var(ddof=1) / mrows * (1 - mrows / n)
                acc["raw"][1] += 1
            K = len(S)
            warm_cost.append(((1 + share * (K - 1)) / K, (3 + share * (K - 3)) / K))
        rm = {k: 100 * math.sqrt(v[0] / max(1, v[1])) for k, v in acc.items()}
        for k in tot:
            tot[k][0] += acc[k][0]
            tot[k][1] += acc[k][1]
        wc = np.mean(warm_cost, 0)
        print(f"{bench:<10} {mdl:<16} {len(sub):>2} runs, {n} rows: contested by the other runs {100 * np.mean(shares) - 100 * AUDIT * (1 - (np.mean(shares) - AUDIT) / (1 - AUDIT)):.0f} % of rows; rows read per candidate {100 * np.mean(shares):.1f} %")
        print(f"     rmse pp: portable map {rm['portable']:.2f} (bias {100 * acc['portable'][2] / acc['portable'][1]:+.2f})   in-run map {rm['inrun']:.2f} (bias {100 * acc['inrun'][2] / max(1, acc['inrun'][1]):+.2f})   raw subset {rm['raw']:.2f}"
              f"   | validation rows over the whole run, share of full reading: portable {100 * wc[0]:.1f} %, in-run {100 * wc[1]:.1f} %")
print("\npooled rmse pp: " + ", ".join(f"{k} {100 * math.sqrt(v[0] / max(1, v[1])):.2f}" for k, v in tot.items()))
