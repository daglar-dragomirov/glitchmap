"""R7. Replay of a failure-map evaluation policy over whole GEPA runs (trajectory held fixed).

Policy "map": the first WARM candidates are validated in full. For every later candidate, the rows are ranked by how
much the earlier candidates disagree on them (variance of the scores READ so far on that row); the top SHARE of the
rows is read, plus a random AUDIT fraction of the rest; every unread row is imputed from the candidate's parent (its
read or imputed value). The map is built only from values the policy itself has read (causal and self-consistent).
Plain alternative at the same number of rows: a uniform random subset, the same parent imputation for unread rows.
Reported per policy: rows read, error of each candidate's estimated validation mean against its real full-validation
mean, agreement of the two rankings, and the real score of the candidate the policy would return.
No model call.
"""

from __future__ import annotations

import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, boot_ci, complete, corr, fmt_ci, mean, val_vec, whole_runs

WARM = 3


def run_policy(st, share, audit, mode, rng):
    n = len(st["prog_candidate_val_subscores"])
    true = [val_vec(st, i) for i in range(n)]
    ids = sorted(true[0])
    parents = [p[0] if p else None for p in st["parent_program_for_candidate"]]
    est = []  # per candidate: row -> value (read or imputed)
    read = []  # per candidate: set of rows actually read
    rows_read = 0
    for c in range(n):
        if c < WARM or parents[c] is None:
            est.append(dict(true[c]))
            read.append(set(ids))
            rows_read += len(ids)
            continue
        p = parents[c]
        if mode == "map":
            u = {}
            for k in ids:
                vals = [est[j][k] for j in range(c) if k in read[j]]
                m_ = mean(vals)
                u[k] = (sum((x - m_) ** 2 for x in vals) / len(vals)) if len(vals) > 1 else 0.25
            order = sorted(ids, key=lambda k: (-u[k], rng.random()))
            top = order[: int(share * len(ids))]
            rest = order[int(share * len(ids)):]
            aud = rng.sample(rest, int(audit * len(rest)))
            chosen = set(top) | set(aud)
        else:
            m = int(share * len(ids)) + int(audit * (len(ids) - int(share * len(ids))))
            chosen = set(rng.sample(ids, m))
        e = {k: (true[c][k] if k in chosen else est[p][k]) for k in ids}
        est.append(e)
        read.append(chosen)
        rows_read += len(chosen)
    tm = [mean(v.values()) for v in true]
    em = [mean(v.values()) for v in est]
    pick = max(range(n), key=lambda i: em[i])
    best = max(range(n), key=lambda i: tm[i])
    late = [i for i in range(n) if i >= WARM]
    return dict(
        rows=rows_read / (n * len(ids)),
        rows_late=mean(len(read[i]) / len(ids) for i in late),
        rmse=math.sqrt(mean((em[i] - tm[i]) ** 2 for i in late)),
        bias=mean(em[i] - tm[i] for i in late),
        r=corr([em[i] for i in late], [tm[i] for i in late]),
        regret=tm[best] - tm[pick],
        same=pick == best,
        top3=tm[pick] >= sorted(tm, reverse=True)[min(2, n - 1)],
    )


res = {}
runs = [(s, d, a, st) for s, d, a, st in whole_runs() if complete(s, a)]
print(f"{len(runs)} complete runs; first {WARM} candidates validated in full; averages over runs and 20 random draws")
print("policy                              rows read (late cand.)  rmse of est. mean   bias    corr(est, real)  returned = real best  in real top 3  regret")
for share, audit in ((0.25, 0.10), (0.33, 0.10), (0.40, 0.10), (0.50, 0.10), (0.33, 0.0), (0.50, 0.0)):
    for mode in ("map", "random"):
        acc = defaultdict(list)
        by_ds = defaultdict(lambda: defaultdict(list))
        for s, d, a, st in runs:
            per = defaultdict(list)
            for rep in range(20):
                rng = random.Random(1000 * rep + 7)
                o = run_policy(st, share, audit, mode, rng)
                for k, v in o.items():
                    per[k].append(float(v))
            for k, v in per.items():
                acc[k].append(mean(v))
                by_ds[d][k].append(mean(v))
        name = f"{mode:<7} top {int(100 * share)} % + audit {int(100 * audit)} %"
        print(f"{name:<34}  {100 * mean(acc['rows_late']):5.1f} %               {100 * mean(acc['rmse']):.2f} pp        {100 * mean(acc['bias']):+.2f}      {mean(acc['r']):.3f}           {100 * mean(acc['same']):5.1f} %            {100 * mean(acc['top3']):5.1f} %       {100 * mean(acc['regret']):.2f} pp")
        res[f"{mode}/{share}/{audit}"] = {k: mean(v) for k, v in acc.items()} | {f"{d}:{k}": mean(v) for d in by_ds for k, v in by_ds[d].items() if k in ("rmse", "regret", "rows_late", "r")}
        if (share, audit) == (0.40, 0.10):
            for d in ("hotpot", "hover", "ifbench"):
                b = by_ds[d]
                print(f"      {d:<8} rows {100 * mean(b['rows_late']):.1f} %, rmse {100 * mean(b['rmse']):.2f} pp, corr {mean(b['r']):.3f}, regret {100 * mean(b['regret']):.2f} pp, returned = real best {100 * mean(b['same']):.0f} %")
print("\nReference: the difference between two full validations of the SAME program has sd about 2.15 pp (HotpotQA) and 1.59 pp (IFBench) on 300 rows (R3).")
(OUT / "r7.json").write_text(json.dumps(res, indent=1))
