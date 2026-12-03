"""R3. Evaluation noise at item level, and the item-level failure map that a GEPA run already pays for.

(a) Test-retest: the same saved candidate (Luna-stand GEPA pool) was scored on the same first 60 PARETO items in
    several screens (PS0-PS4) and once more inside its own GEPA run (validation ids 0..59). Flip rates between two
    independent evaluations of the SAME program give the noise floor of every gate.
(b) The probability that a child identical to its parent passes GEPA's minibatch gate (sum on 3 items strictly
    higher), computed from those flip rates, against the observed pass rate.
(c) Failure map from the candidates x items matrix of each whole run: for the final best program, how many of its
    validation failures are items no candidate of the pool ever solved (dead), items other candidates solve
    (contested), and how the pool's union (per-item oracle) compares with the best single candidate.
No model call.
"""

from __future__ import annotations

import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, OUT, complete, load, mean, ps_nodes, sd, val_vec, whole_runs

# ---------------------------------------------------------------------------------------------- (a) test-retest
evals = defaultdict(list)  # (reflection stand, ds, parent idx) -> list of (source, [scores on the 60 screen items])
order = {}
for node, ds, muts, scores, cfg in ps_nodes():
    if node == "PS5":
        continue  # Haiku task model: another stand
    for key, sc in scores.items():
        if key.startswith("P"):
            ids = list(sc)
            order.setdefault(ds, ids)
            assert ids == order[ds], "screen item order differs between nodes"
            evals[(ds, int(key[1:]))].append((node, [sc[i] for i in ids]))
for ds in ("hotpot", "ifbench"):
    st = load(DATA / "luna" / "runs" / ds / "gepa-s0" / "gepa" / "state.json")
    for (d, p), lst in list(evals.items()):
        if d == ds:
            v = val_vec(st, p)
            lst.append(("gepa-run", [v[i] for i in range(60)]))

out = {}
for ds in ("hotpot", "ifbench"):
    f2p = p2f = nf = npass = 0
    absd, n_pairs, tot_diff = [], 0, []
    ps_only_f2p = ps_only_nf = ps_only_p2f = ps_only_np = 0
    for (d, p), lst in evals.items():
        if d != ds or len(lst) < 2:
            continue
        for (sa, a), (sb, b) in itertools.permutations(lst, 2):
            n_pairs += 1
            tot_diff.append(mean(b) - mean(a))
            for x, y in zip(a, b):
                if x < 1.0:
                    nf += 1
                    f2p += y > x
                else:
                    npass += 1
                    p2f += y < x
                absd.append(abs(y - x))
                if sa != "gepa-run" and sb != "gepa-run":
                    if x < 1.0:
                        ps_only_nf += 1
                        ps_only_f2p += y > x
                    else:
                        ps_only_np += 1
                        ps_only_p2f += y < x
    a, b = f2p / nf, p2f / npass
    out[ds] = dict(pairs=n_pairs // 2, improve_given_imperfect=a, drop_given_perfect=b, mean_abs_item_diff=mean(absd),
                   sd_total_diff_60=sd(tot_diff), n_candidates=len({p for (d, p), lst in evals.items() if d == ds and len(lst) > 1}))
    print(f"{ds}: {out[ds]['n_candidates']} candidates evaluated >= 2 times, {n_pairs // 2} evaluation pairs on the same 60 items")
    print(f"  item imperfect in one evaluation -> higher score in the other: {100 * a:.1f} %  (PS-only pairs: {100 * ps_only_f2p / max(1, ps_only_nf):.1f} %)")
    print(f"  item perfect in one evaluation -> lower score in the other:   {100 * b:.1f} %  (PS-only pairs: {100 * ps_only_p2f / max(1, ps_only_np):.1f} %)")
    print(f"  sd of the difference between two evaluations of the same program on 60 items: {100 * sd(tot_diff):.2f} pp"
          f"  (=> about {100 * sd(tot_diff) * (60 / 300) ** 0.5:.2f} pp on 300 items)")

# ------------------------------------------------------------------------------------ (b) null child at the gate
print("\nGEPA's minibatch gate for a child IDENTICAL to its parent (binary task, 3 items, pass iff sum strictly higher):")
for ds in ("hotpot",):
    a, b = out[ds]["improve_given_imperfect"], out[ds]["drop_given_perfect"]
    for k in (1, 2, 3):
        # k failed items, 3-k passed; fixes ~ Bin(k, a), breaks ~ Bin(3-k, b)
        from math import comb
        p = 0.0
        for fx in range(k + 1):
            for br in range(3 - k + 1):
                if fx > br:
                    p += comb(k, fx) * a**fx * (1 - a) ** (k - fx) * comb(3 - k, br) * b**br * (1 - b) ** (3 - k - br)
        out[ds][f"null_pass_k{k}"] = p
        print(f"  {ds}: {k} failed item(s) in the minibatch -> a null child passes with probability {100 * p:.0f} %")
runs = load(OUT / "r1_children.json") if (OUT / "r1_children.json").exists() else []
# observed pass rate by number of failures in the parent's minibatch, from the whole-run traces
obs = defaultdict(lambda: [0, 0])
for stand, ds, arm, st in whole_runs():
    if not complete(stand, arm) or ds != "hotpot":
        continue
    for e in st["full_program_trace"]:
        if "new_subsample_scores" in e:
            k = sum(1 for s in e["subsample_scores"] if s < 1.0)
            obs[k][0] += 1
            obs[k][1] += e.get("new_program_idx") is not None
for k in sorted(obs):
    n, a_ = obs[k]
    print(f"  hotpot observed (all 5 whole runs with a state): {k} failed item(s): {a_}/{n} proposals passed = {100 * a_ / n:.0f} %")
obs2 = defaultdict(lambda: [0, 0])
for stand, ds, arm, st in whole_runs():
    if not complete(stand, arm) or ds != "hover":
        continue
    for e in st["full_program_trace"]:
        if "new_subsample_scores" in e:
            k = sum(1 for s in e["subsample_scores"] if s < 1.0)
            obs2[k][0] += 1
            obs2[k][1] += e.get("new_program_idx") is not None
for k in sorted(obs2):
    n, a_ = obs2[k]
    print(f"  hover observed: {k} failed item(s): {a_}/{n} = {100 * a_ / n:.0f} %")

# ------------------------------------------------------------------------------------------- (c) failure map
print("\nFailure map from each run's own candidates x validation-items matrix (final best program):")
print("run                              best   fails  dead  contested  oracle(pool)  best-vs-oracle gap  dead share of fails")
rows = []
for stand, ds, arm, st in whole_runs():
    if not complete(stand, arm):
        continue
    n = len(st["prog_candidate_val_subscores"])
    vecs = [val_vec(st, i) for i in range(n)]
    items = sorted(vecs[0])
    means = [mean(v.values()) for v in vecs]
    best = max(range(n), key=lambda i: means[i])
    oracle = {k: max(v[k] for v in vecs) for k in items}
    fails = [k for k in items if vecs[best][k] < 1.0]
    dead = [k for k in fails if oracle[k] <= vecs[best][k]]
    cont = [k for k in fails if oracle[k] > vecs[best][k]]
    # stricter: items no candidate ever gets perfect
    never = [k for k in items if oracle[k] < 1.0]
    r = dict(stand=stand, ds=ds, arm=arm, best=means[best], n_fail=len(fails), dead=len(dead), contested=len(cont),
             oracle=mean(oracle.values()), never_perfect=len(never), n=len(items), ncand=n)
    rows.append(r)
    print(f"{stand:<8}{ds:<8}{arm:<17} {100 * means[best]:5.1f}  {len(fails):>4}  {len(dead):>4}   {len(cont):>4}       {100 * r['oracle']:5.1f}        {100 * (r['oracle'] - means[best]):+5.1f} pp          {100 * len(dead) / max(1, len(fails)):.0f} %")
for ds in ("hotpot", "hover", "ifbench"):
    sub = [r for r in rows if r["ds"] == ds and r["stand"] != "replica"]
    print(f"  {ds}: mean best {100 * mean(r['best'] for r in sub):.1f}, pool oracle {100 * mean(r['oracle'] for r in sub):.1f}, "
          f"dead share of the best's failures {100 * mean(r['dead'] / max(1, r['n_fail']) for r in sub):.0f} %, "
          f"items no candidate ever solved {100 * mean(r['never_perfect'] / r['n'] for r in sub):.1f} % of the validation set")
out["failure_map"] = rows
(OUT / "r3.json").write_text(json.dumps(out, indent=1))
