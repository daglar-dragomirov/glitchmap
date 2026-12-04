"""E7: which return rule repairs the winner's curse of argmax-on-validation?  (RIDER-4D plan, open question S1b.)

Cross-fitted on the validation rows of every saved run read in full: a rule sees 4/5 of the rows, returns one
candidate, and is scored on the held-out 1/5 (20 random partitions x 5 folds). Rows are independent draws, so the
held-out score is an honest estimate of the returned program on new items of the same distribution.

Rules (all use only the candidates x items matrix and the lineage):
  argmax        highest validation mean (what GEPA, MIPROv2 and most loops return)
  champion z    walk the candidates in discovery order; the incumbent is replaced only by a candidate that beats it by
                z paired standard errors on the rows (z = 0.5, 1, 1.64)
  seed-unless z the argmax, but only if it beats the seed by z paired standard errors; otherwise the seed
  lineage-JS    every parent->child step is shrunk by positive-part James-Stein with the step's own paired standard
                error; a candidate's score is the seed's mean plus its shrunk steps; argmax of that
  lineage-EB    the same with one tau^2 per run, estimated from all later steps (children of non-seed parents)
  oracle        the best candidate on the held-out rows (upper bound, not a rule)

Run: python e7_return_rules.py > ../out/e7_return_rules.txt
"""
import numpy as np
from fmlib import local_whole_runs, server_states

REP, FOLDS = 20, 5
runs = [r for r in server_states() if not r["name"].startswith("loop/") or "/plain/" in r["name"]] + local_whole_runs()
runs = [r for r in runs if len(r["S"]) >= 8 and not np.isnan(r["S"]).any()]


def paired(Sa, Sb):
    d = Sa - Sb
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d)) + 1e-9


def rules(S, par):
    """Return {rule: picked index} from the in-fold matrix S."""
    K, n = S.shape
    m = S.mean(1)
    out = {"argmax": int(np.argmax(m))}
    for z in (0.5, 1.0, 1.64):
        inc = 0
        for c in range(1, K):
            d, se = paired(S[c], S[inc])
            if d / se > z:
                inc = c
        out[f"champion z={z}"] = inc
    b = out["argmax"]
    for z in (1.0, 1.64):
        d, se = paired(S[b], S[0])
        out[f"seed-unless z={z}"] = b if (b == 0 or d / se > z) else 0
    steps = {}
    for c in range(1, K):
        p = par[c]
        if p is None:
            continue
        steps[c] = paired(S[c], S[p])
    later = [(d, se) for c, (d, se) in steps.items() if par[c] != 0]
    tau2 = max(0.0, float(np.mean([d * d - se * se for d, se in later]))) if len(later) >= 3 else None
    for name in ("lineage-JS", "lineage-EB"):
        sm = np.full(K, -np.inf)
        sm[0] = m[0]
        for c in range(1, K):
            p = par[c]
            if p is None:
                sm[c] = m[c]
                continue
            d, se = steps[c]
            if name == "lineage-JS" or tau2 is None or p == 0:
                lam = max(0.0, 1.0 - se * se / (d * d)) if d != 0 else 0.0
            else:
                lam = tau2 / (tau2 + se * se)
            sm[c] = sm[p] + lam * d
        out[name] = int(np.argmax(sm))
    return out


def boot(v, n=4000, seed=0):
    v = np.asarray(v, dtype=float)
    rng = np.random.default_rng(seed)
    bs = v[rng.integers(0, len(v), size=(n, len(v)))].mean(1)
    return v.mean(), np.quantile(bs, 0.025), np.quantile(bs, 0.975)


res = []
rng = np.random.default_rng(1)
for r in runs:
    S, par = r["S"], r["parents"]
    K, n = S.shape
    acc = {}
    below_seed = {}
    for _ in range(REP):
        perm = rng.permutation(n)
        for f in np.array_split(perm, FOLDS):
            mask = np.ones(n, dtype=bool)
            mask[f] = False
            pick = rules(S[:, mask], par)
            out_mean = S[:, f].mean(1)
            pick["oracle"] = int(np.argmax(out_mean))
            for k, c in pick.items():
                acc.setdefault(k, []).append(out_mean[c] * len(f))
                below_seed.setdefault(k, []).append(c)
            acc.setdefault("seed", []).append(out_mean[0] * len(f))
    res.append({"name": r["name"], "bench": r["bench"], "n": n, "K": K,
                "honest": {k: sum(v) / (REP * n) for k, v in acc.items()},
                "seed_share": {k: float(np.mean(np.array(v) == 0)) for k, v in below_seed.items()},
                "app": float(S.mean(1).max())})


def table(sub, title):
    if not sub:
        return
    print(f"--- {title} ({len(sub)} runs) ---")
    names = [k for k in sub[0]["honest"] if k not in ("argmax", "seed")]
    a = np.array([x["honest"]["argmax"] for x in sub])
    s = np.array([x["honest"]["seed"] for x in sub])
    print(f"  seed {100 * s.mean():.2f}   argmax: honest {100 * a.mean():.2f}, reported {100 * np.mean([x['app'] for x in sub]):.2f} (optimism {100 * np.mean([x['app'] for x in sub]) - 100 * a.mean():+.2f} pp); "
          f"runs where the argmax is honestly below the seed: {100 * np.mean(a < s):.0f} %")
    for k in names:
        v = np.array([x["honest"][k] for x in sub])
        d = boot(v - a)
        print(f"  {k:<18} honest {100 * v.mean():6.2f}   minus argmax {100 * d[0]:+.2f} [{100 * d[1]:+.2f}, {100 * d[2]:+.2f}]   below the seed in {100 * np.mean(v < s):3.0f} % of runs   returns the seed in {100 * np.mean([x['seed_share'][k] for x in sub]):3.0f} % of folds")
    print()


big = [x for x in res if x["n"] >= 100]
small = [x for x in res if x["n"] < 100]
print(f"runs: {len(res)}\n")
table(small, "validation sets under 100 rows (AIME 45, GPQA 45, BFCL 49, BIRD 50, NATURAL PLAN 50, ToolHop 50)")
table(big, "validation sets of 100+ rows")
for b in sorted({x["bench"] for x in res}):
    table([x for x in res if x["bench"] == b], b)
