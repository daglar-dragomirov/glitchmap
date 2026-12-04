"""E5: how much of a run's reported progress is selection noise, and when could it have stopped?

For every saved run whose candidates were read in full: the apparent best-so-far (max of the validation means, what
the optimizer reports) against a cross-fitted "honest" best-so-far: the leader is chosen on 4/5 of the validation rows
and scored on the remaining 1/5, averaged over folds and 20 random partitions. Item-level sampling noise is
independent across rows, so the held-out fifth is free of the winner's curse of the selection.

Then a stopping rule that uses only the matrix: stop when the cross-fitted leader score has not risen by more than eps
over the last m validated candidates.

Run: python e5_honest_progress.py > ../out/e5_honest_progress.txt
"""
import numpy as np
from fmlib import local_whole_runs, server_states

REP, FOLDS = 20, 5
runs = [r for r in server_states() if not r["name"].startswith("loop/") or "/plain/" in r["name"]] + local_whole_runs()
runs = [r for r in runs if len(r["S"]) >= 8 and not np.isnan(r["S"]).any() and r["disc"] and r["total"]]
print(f"runs: {len(runs)}\n")


def crossfit_curve(S, rng):
    """h[k] = honest score of the leader among candidates 0..k (leader chosen on the other folds)."""
    K, n = S.shape
    h = np.zeros(K)
    for _ in range(REP):
        perm = rng.permutation(n)
        folds = np.array_split(perm, FOLDS)
        tot = S.sum(1)
        for f in folds:
            out_sum = S[:, f].sum(1)
            in_mean = (tot - out_sum) / (n - len(f))
            lead = np.zeros(K, dtype=int)
            best = 0
            for k in range(K):
                if in_mean[k] > in_mean[best]:
                    best = k
                lead[k] = best
            h += out_sum[lead] / n  # folds weighted by size -> a mean over all rows
    return h / REP


def boot(v, n=4000, seed=0):
    v = np.asarray(v, dtype=float)
    rng = np.random.default_rng(seed)
    bs = v[rng.integers(0, len(v), size=(n, len(v)))].mean(1)
    return v.mean(), np.quantile(bs, 0.025), np.quantile(bs, 0.975)


def f3(t):
    return f"{100 * t[0]:+.2f} [{100 * t[1]:+.2f}, {100 * t[2]:+.2f}]"


rows = []
rng = np.random.default_rng(0)
for r in runs:
    S = r["S"]
    K, n = S.shape
    truth = S.mean(1)
    app = np.maximum.accumulate(truth)
    h = crossfit_curve(S, rng)
    disc = np.array(r["disc"], dtype=float)
    total = max(float(r["total"]), disc.max())
    kf = {f: max(1, int((disc <= f * total).sum())) for f in (0.25, 0.5, 0.75, 1.0)}
    rows.append({"name": r["name"], "bench": r["bench"], "n": n, "K": K, "app": app, "h": h, "kf": kf, "disc": disc, "total": total,
                 "qwen": ("r15" in r["name"] or "r160" in r["name"] or "r161" in r["name"])})


def table(sub, title):
    if not sub:
        return
    print(f"--- {title} ({len(sub)} runs) ---")
    g = lambda key, a, b: [x[key][x["kf"][b] - 1] - x[key][x["kf"][a] - 1] for x in sub]
    seed_gain_app = [x["app"][-1] - x["app"][0] for x in sub]
    seed_gain_h = [x["h"][-1] - x["h"][0] for x in sub]
    print(f"  gain over the seed at the end:      apparent {f3(boot(seed_gain_app))}   honest {f3(boot(seed_gain_h))}")
    print(f"  winner's curse of the final pick (apparent best - honest): {f3(boot([x['app'][-1] - x['h'][-1] for x in sub]))}")
    for a, b in ((0.25, 0.5), (0.5, 1.0), (0.75, 1.0)):
        ga, gh = g("app", a, b), g("h", a, b)
        print(f"  budget {int(100 * a)} -> {int(100 * b)} %: apparent {f3(boot(ga))}   honest {f3(boot(gh))}   runs with honest gain > +0.5 pp: {100 * np.mean(np.array(gh) > 0.005):.0f} %")
    share = [(x["h"][x["kf"][0.5] - 1] - x["h"][0]) / max(1e-9, x["h"][-1] - x["h"][0]) for x in sub if x["h"][-1] - x["h"][0] > 0.02]
    print(f"  share of the final honest gain already reached at 25 / 50 % of the budget (runs with honest gain > 2 pp, n {len(share)}): "
          f"{100 * np.median([(x['h'][x['kf'][0.25] - 1] - x['h'][0]) / (x['h'][-1] - x['h'][0]) for x in sub if x['h'][-1] - x['h'][0] > 0.02]):.0f} % / {100 * np.median(share):.0f} % (medians)")
    print()


big = [x for x in rows if x["n"] >= 100]
table(big, "all runs with >= 100 validation rows")
for b in sorted({x["bench"] for x in rows}):
    table([x for x in rows if x["bench"] == b], b)
table([x for x in big if x["qwen"]], "Qwen3-14B task model")
table([x for x in rows if x["n"] < 100], "validation sets under 100 rows")

# ---- stopping rule replay: needs the honest curve as it would be computed online (leader among 0..k only: h[k] is causal)
print("=== stopping rule: stop after candidate k when h[k] - h[k-m] <= eps (cross-fitted leader score flat over the last m validated candidates) ===")
print(f"{'m':>2} {'eps pp':>6} | {'stopped':>8} {'budget used (median / mean)':>28} | {'honest loss vs full run':>26} | {'apparent loss':>14} | runs losing > 1 pp honest")
for m in (3, 4, 5, 6, 8):
    for eps in (0.0, 0.003):
        used, loss_h, loss_a, stopped = [], [], [], 0
        for x in big:
            h, K = x["h"], x["K"]
            ks = next((k for k in range(m, K) if h[k] - h[k - m] <= eps), None)
            if ks is None or ks == K - 1:
                used.append(1.0)
                loss_h.append(0.0)
                loss_a.append(0.0)
                continue
            stopped += 1
            # the run would have ended when the (ks+1)-th candidate's validation was done: just before the next discovery
            calls = x["disc"][ks + 1] if ks + 1 < K else x["total"]
            used.append(min(1.0, calls / x["total"]))
            loss_h.append(h[-1] - h[ks])
            loss_a.append(x["app"][-1] - x["app"][ks])
        lh = boot(loss_h)
        print(f"{m:>2} {100 * eps:>6.1f} | {stopped:>3}/{len(big):<4} {100 * np.median(used):>10.0f} % / {100 * np.mean(used):>4.0f} %        | {f3(lh):>26} | {100 * np.mean(loss_a):>+12.2f}   | {100 * np.mean(np.array(loss_h) > 0.01):.0f} %")
print()
print("per-benchmark, rule m = 5, eps = 0:")
for b in sorted({x["bench"] for x in big}):
    sub = [x for x in big if x["bench"] == b]
    used, loss_h = [], []
    for x in sub:
        h, K = x["h"], x["K"]
        ks = next((k for k in range(5, K) if h[k] - h[k - 5] <= 0.0), None)
        if ks is None or ks == K - 1:
            used.append(1.0)
            loss_h.append(0.0)
        else:
            used.append(min(1.0, (x["disc"][ks + 1] if ks + 1 < K else x["total"]) / x["total"]))
            loss_h.append(h[-1] - h[ks])
    print(f"  {b:<10} runs {len(sub):>2}  budget used mean {100 * np.mean(used):.0f} %  honest loss {100 * np.mean(loss_h):+.2f} pp (max {100 * np.max(loss_h):+.2f})")
