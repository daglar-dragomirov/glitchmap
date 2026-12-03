"""R7b. Does a sparse (failure-map) validation predict a FRESH evaluation as well as the full validation does?

The candidates of the Luna-stand GEPA runs (HotpotQA, IFBench) were later re-scored on validation rows 0..59 in the
screens PS0-PS4: an independent evaluation of the same programs. For each such candidate (index >= 3):
  full   = its realized GEPA-run scores on rows 0..59 (what GEPA paid 300 rows for),
  sparse = the estimate of the R7 "map" policy (top 40 % of rows by pool disagreement + 10 % audit, the rest imputed
           from the parent), restricted to rows 0..59,
  fresh  = the mean of its PS evaluations on rows 0..59.
If sparse is as close to fresh as full is, the unread rows carried no usable information. No model call.
"""

from __future__ import annotations

import math
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, corr, load, mean, ps_nodes, val_vec

WARM, SHARE, AUDIT = 3, 0.40, 0.10


def estimates(st, rng, mode="map"):
    n = len(st["prog_candidate_val_subscores"])
    true = [val_vec(st, i) for i in range(n)]
    ids = sorted(true[0])
    parents = [p[0] if p else None for p in st["parent_program_for_candidate"]]
    est, read = [], []
    for c in range(n):
        if c < WARM or parents[c] is None:
            est.append(dict(true[c]))
            read.append(set(ids))
            continue
        if mode == "map":
            u = {}
            for k in ids:
                vals = [est[j][k] for j in range(c) if k in read[j]]
                m_ = mean(vals)
                u[k] = (sum((x - m_) ** 2 for x in vals) / len(vals)) if len(vals) > 1 else 0.25
            order = sorted(ids, key=lambda k: (-u[k], rng.random()))
            cut = int(SHARE * len(ids))
            chosen = set(order[:cut]) | set(rng.sample(order[cut:], int(AUDIT * (len(ids) - cut))))
        else:
            cut = int(SHARE * len(ids))
            chosen = set(rng.sample(ids, cut + int(AUDIT * (len(ids) - cut))))
        est.append({k: (true[c][k] if k in chosen else est[parents[c]][k]) for k in ids})
        read.append(chosen)
    return true, est


fresh = defaultdict(list)
for node, ds, muts, scores, cfg in ps_nodes():
    if node == "PS5":
        continue
    for key, sc in scores.items():
        if key.startswith("P"):
            fresh[(ds, int(key[1:]))].append(mean(sc.values()))

for ds in ("hotpot", "ifbench"):
    st = load(DATA / "luna" / "runs" / ds / "gepa-s0" / "gepa" / "state.json")
    cands = sorted(p for (d, p) in fresh if d == ds and p >= WARM)
    e_full, e_map, e_rand = [], [], []
    f_, g_, m_ = [], [], []
    for rep in range(40):
        rng = random.Random(rep)
        true, est = estimates(st, rng, "map")
        _, est_r = estimates(st, random.Random(1000 + rep), "random")
        for p in cands:
            F = mean(fresh[(ds, p)])
            G = mean(true[p][k] for k in range(60))
            E = mean(est[p][k] for k in range(60))
            Er = mean(est_r[p][k] for k in range(60))
            e_full.append((G - F) ** 2)
            e_map.append((E - F) ** 2)
            e_rand.append((Er - F) ** 2)
            if rep == 0:
                f_.append(F)
                g_.append(G)
                m_.append(E)
    print(f"{ds}: {len(cands)} candidates with a fresh evaluation on rows 0..59 (mean {mean(len(fresh[(ds, p)]) for p in cands):.1f} evaluations each)")
    print(f"  rmse against the fresh evaluation: full validation {100 * math.sqrt(mean(e_full)):.2f} pp; map-sparse (46 % of rows) {100 * math.sqrt(mean(e_map)):.2f} pp; random-sparse (46 %) {100 * math.sqrt(mean(e_rand)):.2f} pp")
    print(f"  correlation with the fresh evaluation across candidates: full {corr(g_, f_):.2f}, map-sparse {corr(m_, f_):.2f}")
