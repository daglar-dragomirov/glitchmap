"""R6. The gate, the Pareto front and the budget curve, read against item-level failure knowledge.

1. Gate passes by what the run knew about the failed training item from its OTHER evaluations (leave this iteration
   out): never solved elsewhere / solved elsewhere / not seen elsewhere -> pass rate, and the full-validation change
   of the children that passed.
2. How much of a gate pass is a re-roll: mixture estimate from the null pass probability of R3.
3. Is a 'win' on GEPA's per-item Pareto front real? For validation rows the parent solves while k earlier candidates
   fail: how often the child keeps the solve, by how many earlier candidates also solved it.
4. Budget curve: best validation score so far at 25 / 50 / 75 / 100 % of the metric calls (what doubling the number
   of validated candidates could buy), and the same for the best-so-far CHAIN re-read on the final candidates.
No model call.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, boot_ci, complete, fmt_ci, load, mean, val_vec, whole_runs

res = {}
# -------------------------------------------------------------------------------------------- 1. gate by item
print("1. Single-failure minibatches: what the rest of the run says about the failed training item")
agg = defaultdict(lambda: dict(n=0, passed=0, dval=[]))
for stand, ds, arm, st in whole_runs():
    if not complete(stand, arm):
        continue
    n = len(st["prog_candidate_val_subscores"])
    vm = [mean(val_vec(st, i).values()) for i in range(n)]
    ev = defaultdict(list)  # train item -> [(iteration, score)]
    for e in st["full_program_trace"]:
        for key in ("subsample_scores", "new_subsample_scores"):
            if key in e:
                for k, s in zip(e["subsample_ids"], e[key]):
                    ev[k].append((e["i"], s))
    for e in st["full_program_trace"]:
        if "new_subsample_scores" not in e:
            continue
        failed = [(k, s) for k, s in zip(e["subsample_ids"], e["subsample_scores"]) if s < 1.0]
        if len(failed) != 1:
            continue
        k, s = failed[0]
        other = [x for it, x in ev[k] if it != e["i"]]
        if not other:
            cat = "not seen elsewhere"
        elif max(other) > s:
            cat = "solved (higher score) elsewhere"
        else:
            cat = "never above this score elsewhere"
        for key in ((ds, cat), ("all", cat)):
            a = agg[key]
            a["n"] += 1
            if e.get("new_program_idx") is not None:
                a["passed"] += 1
                c, p = e["new_program_idx"], e["selected_program_candidate"]
                a["dval"].append(vm[c] - vm[p])
for (ds, cat), a in sorted(agg.items()):
    dv = a["dval"]
    line = f"  {ds:<8}{cat:<34} proposals {a['n']:>4}, passed the gate {a['passed']:>3} ({100 * a['passed'] / a['n']:.0f} %)"
    if len(dv) >= 5:
        line += f"; of those, full-validation change vs parent {fmt_ci(boot_ci(dv))} pp, better than parent {100 * sum(x > 0 for x in dv) / len(dv):.0f} %"
    print(line)
    res[f"1/{ds}/{cat}"] = dict(n=a["n"], passed=a["passed"], dval=boot_ci(dv) if dv else None, pos=(sum(x > 0 for x in dv) / len(dv) if dv else None))

# ------------------------------------------------------------------------------------- 2. noise share of passes
print("\n2. Share of gate passes that a child identical to its parent would also have produced (HotpotQA)")
r3 = load(OUT / "r3.json")["hotpot"]
obs = {1: (68, 212), 2: (45, 64), 3: (13, 26)}
for k, (a_, n_) in obs.items():
    null = r3[f"null_pass_k{k}"]
    rate = a_ / n_
    # two-point mixture: a share pi of proposals truly fix their failed item(s) and pass with ~0.9; the rest behave like the parent
    pi = max(0.0, (rate - null) / (0.9 - null))
    noise_share = (1 - pi) * null / rate
    print(f"  {k} failed item(s): observed pass rate {100 * rate:.0f} %, null {100 * null:.0f} % -> about {100 * pi:.0f} % of proposals really fix their minibatch; "
          f"about {100 * noise_share:.0f} % of the passes are re-rolls")
    res[f"2/k{k}"] = dict(obs=rate, null=null, real_fix_share=pi, noise_share_of_passes=noise_share)

# ------------------------------------------------------------------------------------- 3. are Pareto wins real
print("\n3. Validation rows the parent solves: does the child keep the solve? By the share of earlier candidates that also solve the row")
keep = defaultdict(lambda: [0, 0])
gain = defaultdict(lambda: [0, 0])
for stand, ds, arm, st in whole_runs():
    if not complete(stand, arm):
        continue
    n = len(st["prog_candidate_val_subscores"])
    vecs = [val_vec(st, i) for i in range(n)]
    for e in st["full_program_trace"]:
        c = e.get("new_program_idx")
        if c is None or c < 5:
            continue
        p = e["selected_program_candidate"]
        for k in vecs[p]:
            others = [vecs[j][k] for j in range(c) if j != p]
            sh = mean(1.0 if x >= 1.0 else 0.0 for x in others)
            b = "0 % (parent is the only solver)" if sh == 0 else "1-25 %" if sh <= 0.25 else "26-75 %" if sh <= 0.75 else "76-99 %" if sh < 1 else "100 %"
            if vecs[p][k] >= 1.0:
                for key in ((ds, b), ("all", b)):
                    keep[key][0] += 1
                    keep[key][1] += vecs[c][k] >= 1.0
            else:
                for key in ((ds, b), ("all", b)):
                    gain[key][0] += 1
                    gain[key][1] += vecs[c][k] > vecs[p][k]
order = ["0 % (parent is the only solver)", "1-25 %", "26-75 %", "76-99 %", "100 %"]
for ds in ("hotpot", "hover", "ifbench", "all"):
    print(f"  {ds}: child keeps a row its parent solves: " + "; ".join(f"others solving {b}: {100 * keep[(ds, b)][1] / max(1, keep[(ds, b)][0]):.0f} % (n {keep[(ds, b)][0]})" for b in order))
    print(f"  {ds}: child improves a row its parent fails:  " + "; ".join(f"others solving {b}: {100 * gain[(ds, b)][1] / max(1, gain[(ds, b)][0]):.0f} % (n {gain[(ds, b)][0]})" for b in order))
    res[f"3/{ds}"] = {b: dict(keep=keep[(ds, b)][1] / max(1, keep[(ds, b)][0]), n_keep=keep[(ds, b)][0], gain=gain[(ds, b)][1] / max(1, gain[(ds, b)][0]), n_gain=gain[(ds, b)][0]) for b in order}

# ------------------------------------------------------------------------------------------- 4. budget curve
print("\n4. Best validation score so far by share of the budget (complete runs; pp over the seed)")
curve = defaultdict(lambda: defaultdict(list))
for stand, ds, arm, st in whole_runs():
    if not complete(stand, arm):
        continue
    n = len(st["prog_candidate_val_subscores"])
    vm = [mean(val_vec(st, i).values()) for i in range(n)]
    disc = st["num_metric_calls_by_discovery"]
    total = st["total_num_evals"]
    for frac in (0.25, 0.5, 0.75, 1.0):
        avail = [vm[i] for i in range(n) if disc[i] <= frac * total]
        curve[ds][frac].append(100 * (max(avail) - vm[0]))
        curve["all"][frac].append(100 * (max(avail) - vm[0]))
for ds in ("hotpot", "hover", "ifbench", "all"):
    c = curve[ds]
    d = [b - a for a, b in zip(c[0.5], c[1.0])]
    print(f"  {ds:<8} n {len(c[1.0]):>2}: 25 % {mean(c[0.25]):+.1f}, 50 % {mean(c[0.5]):+.1f}, 75 % {mean(c[0.75]):+.1f}, 100 % {mean(c[1.0]):+.1f};"
          f"  second half of the budget adds {fmt_ci(boot_ci(d), scale=1.0)} pp on validation (selection-optimistic)")
    res[f"4/{ds}"] = {str(f): mean(v) for f, v in c.items()} | {"second_half": boot_ci(d)}
(OUT / "r6.json").write_text(json.dumps(res, indent=1))
