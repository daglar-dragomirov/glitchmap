"""G1u: the library FailureMap (glitchmap.failmap) replayed on saved whole GEPA runs, as an optimizer-agnostic
consumer would call it: record() what was read, plan_rows() for a new candidate, estimate() against its parent.
Reproduces the rethink's R7 policy (top 40 % + 10 % audit, first 3 candidates in full) through the public API, with
and without the audit shift. No model call. Data: docs/rethink-replays/data (unpack_data.py).
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "docs" / "rethink-replays"))
from common import complete, corr, mean, val_vec, whole_runs  # noqa: E402

from glitchmap.failmap import FailureMap  # noqa: E402

WARM = 3


def replay(st, top, audit, shift, seed, mode="map"):
    n = len(st["prog_candidate_val_subscores"])
    true = [val_vec(st, i) for i in range(n)]
    ids = sorted(true[0])
    parents = [p[0] if p else None for p in st["parent_program_for_candidate"]]
    fm = FailureMap(ids)
    em, read_share = [], []
    rng = random.Random(seed)
    for c in range(n):
        if c < WARM or parents[c] is None:
            fm.record_many(c, true[c])
            em.append(mean(true[c].values()))
            continue
        if mode == "map":
            plan = fm.plan_rows(top=top, audit=audit * (1 - top), seed=rng.randrange(1 << 30))
        else:
            k = round(top * len(ids)) + round(audit * (1 - top) * len(ids))
            rows = rng.sample(ids, k)
            plan = {"rows": rows, "strata": {i: "audit" for i in rows}}
        fm.record_many(c, {i: true[c][i] for i in plan["rows"]})
        e = fm.estimate(c, parents[c], plan, audit_shift=shift)
        em.append(e["estimate"])
        read_share.append(e["read"] / len(ids))
    tm = [mean(v.values()) for v in true]
    late = [i for i in range(n) if i >= WARM and parents[i] is not None]
    pick = max(range(n), key=lambda i: em[i])
    return {
        "rows_late": mean(read_share),
        "rmse": math.sqrt(mean((em[i] - tm[i]) ** 2 for i in late)),
        "r": corr([em[i] for i in late], [tm[i] for i in late]),
        "top3": float(tm[pick] >= sorted(tm, reverse=True)[min(2, n - 1)]),
        "regret": max(tm) - tm[pick],
    }


runs = [(s, d, a, st) for s, d, a, st in whole_runs() if complete(s, a)]
print(f"{len(runs)} complete runs, 20 draws each")
for mode, shift in (("map", False), ("map", True), ("random", False), ("random", True)):
    acc = {k: [] for k in ("rows_late", "rmse", "r", "top3", "regret")}
    for s, d, a, st in runs:
        per = [replay(st, 0.40, 0.10, shift, 1000 * rep + 7, mode) for rep in range(20)]
        for k in acc:
            acc[k].append(mean(p[k] for p in per))
    print(f"{mode:<7} audit_shift={shift!s:<5}  rows {100 * mean(acc['rows_late']):.1f} %  rmse "
          f"{100 * mean(acc['rmse']):.2f} pp  corr {mean(acc['r']):.3f}  top3 {100 * mean(acc['top3']):.1f} %  "
          f"regret {100 * mean(acc['regret']):.2f} pp")
