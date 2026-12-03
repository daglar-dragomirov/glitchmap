"""R1. Where a GEPA run's metric calls go, and what the minibatch gate lets through.

For every saved whole run (GLM stand 2026-11-30: 6 runs with a state; Luna stand 2026-12-02: 12; the exact replication
of the GEPA team's pipeline: 2 complete + 4 killed early): iterations skipped / proposed / accepted, rows spent, and
for every accepted child the paired change on the full validation set against its own parent. No model call.
"""

from __future__ import annotations

import json

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, boot_ci, complete, fmt_ci, mean, sd, val_vec, whole_runs

rows, children = [], []
for stand, ds, arm, st in whole_runs():
    tr = st["full_program_trace"]
    ncand = len(st["prog_candidate_val_subscores"])
    vmean = [mean(val_vec(st, i).values()) for i in range(ncand)]
    nval = len(val_vec(st, 0))
    n_skip = sum(1 for e in tr if "subsample_scores" not in e)
    prop = [e for e in tr if "new_subsample_scores" in e]
    acc = [e for e in prop if e.get("new_program_idx") is not None]
    total = st.get("total_num_evals") or 0
    best = max(range(ncand), key=lambda i: vmean[i])
    lin, c = [], best
    while c is not None:
        lin.append(c)
        p = st["parent_program_for_candidate"][c]
        c = p[0] if p and p[0] is not None else None
    lin = set(lin)
    deltas = []
    for e in acc:
        c, p = e["new_program_idx"], e["selected_program_candidate"]
        vc, vp = val_vec(st, c), val_vec(st, p)
        d = mean(vc[k] - vp[k] for k in vc)
        best_before = max(vmean[:c])
        rec = dict(
            stand=stand, ds=ds, arm=arm, child=c, parent=p, dval=d,
            improves_leader=vmean[c] > best_before, on_lineage=c in lin,
            margin=round(sum(e["new_subsample_scores"]) - sum(e["subsample_scores"]), 4),
            nfail=sum(1 for s in e["subsample_scores"] if s < 1.0),
            parent_val=vmean[p], child_val=vmean[c], parent_is_leader=abs(vmean[p] - best_before) < 1e-12,
            fixes=sum(1 for k in vc if vp[k] < 1.0 and vc[k] > vp[k]), breaks=sum(1 for k in vc if vc[k] < vp[k]),
            nval=nval, calls_at=st["num_metric_calls_by_discovery"][c],
        )
        children.append(rec)
        deltas.append(d)
    rows.append(dict(
        stand=stand, ds=ds, arm=arm, iters=len(tr), skipped=n_skip, proposed=len(prop), accepted=len(acc),
        minibatch=len(tr[0]["subsample_ids"]), nval=nval, total_calls=total,
        share_calls_fullval=nval * ncand / total if total else None,
        gate_pass=len(acc) / len(prop) if prop else None, seed_val=vmean[0], best_val=vmean[best], best_idx=best,
        frac_budget_at_best=(st["num_metric_calls_by_discovery"][best] / total if total else None),
        n_lineage=len(lin) - 1, acc_dval_mean=mean(deltas), acc_dval_sd=sd(deltas),
        acc_pos=sum(x > 0 for x in deltas), acc_neg=sum(x < 0 for x in deltas),
        acc_leader=sum(1 for r in children[-len(acc):] if r["improves_leader"]) if acc else 0,
    ))

print("run                                iter skip prop acc gate val%calls seed->best  best@budget  acc dVal mean (sd)   >0  <0 leader+ lineage")
for r in rows:
    print(
        f"{r['stand']:<8}{r['ds']:<8}{r['arm']:<17}{r['iters']:>4} {r['skipped']:>4} {r['proposed']:>4} {r['accepted']:>3} "
        f"{r['gate_pass']:.2f}  {100 * (r['share_calls_fullval'] or 0):5.1f}   {100 * r['seed_val']:.1f}->{100 * r['best_val']:.1f}"
        f"   {100 * (r['frac_budget_at_best'] or 0):5.1f} %     {100 * r['acc_dval_mean']:+.2f} ({100 * r['acc_dval_sd']:.2f})   "
        f"{r['acc_pos']:>2}  {r['acc_neg']:>2}   {r['acc_leader']:>2}     {r['n_lineage']}"
    )


def summarize(name, recs):
    if not recs:
        return
    d = [r["dval"] for r in recs]
    n = len(recs)
    print(f"\n{name}: {n} accepted children")
    print(f"  paired change on full validation vs own parent: mean {fmt_ci(boot_ci(d))} pp; sd {100 * sd(d):.2f}; median {100 * sorted(d)[n // 2]:+.2f}")
    print(f"  better than parent {sum(x > 0 for x in d)} ({100 * sum(x > 0 for x in d) / n:.0f} %), equal {sum(x == 0 for x in d)}, worse {sum(x < 0 for x in d)} ({100 * sum(x < 0 for x in d) / n:.0f} %)")
    for thr in (0.01, 0.02, 0.03):
        print(f"  gain >= {100 * thr:.0f} pp: {sum(x >= thr for x in d)} ({100 * sum(x >= thr for x in d) / n:.0f} %);  loss <= -{100 * thr:.0f} pp: {sum(x <= -thr for x in d)} ({100 * sum(x <= -thr for x in d) / n:.0f} %)")
    print(f"  became the new leader: {sum(r['improves_leader'] for r in recs)} ({100 * sum(r['improves_leader'] for r in recs) / n:.0f} %); on the final best's ancestry: {sum(r['on_lineage'] for r in recs)} ({100 * sum(r['on_lineage'] for r in recs) / n:.0f} %)")
    for m in sorted({r["margin"] for r in recs}):
        sub = [r["dval"] for r in recs if r["margin"] == m]
        if len(sub) >= 8:
            print(f"    gate margin {m:+.2f}: n {len(sub)}, dVal {fmt_ci(boot_ci(sub))}, share > 0: {100 * sum(x > 0 for x in sub) / len(sub):.0f} %")
    for k in sorted({r["nfail"] for r in recs}):
        sub = [r["dval"] for r in recs if r["nfail"] == k]
        if len(sub) >= 5:
            print(f"    imperfect items in the parent's minibatch = {k}: n {len(sub)}, dVal {fmt_ci(boot_ci(sub))}, share > 0: {100 * sum(x > 0 for x in sub) / len(sub):.0f} %")
    for flag in (True, False):
        sub = [r["dval"] for r in recs if r["parent_is_leader"] == flag]
        if len(sub) >= 5:
            print(f"    parent was the leader = {flag}: n {len(sub)}, dVal {fmt_ci(boot_ci(sub))}, share > 0 {100 * sum(x > 0 for x in sub) / len(sub):.0f} %")
    seedkids = [r["dval"] for r in recs if r["parent"] == 0]
    rest = [r["dval"] for r in recs if r["parent"] != 0]
    if seedkids and rest:
        print(f"    children of the seed: n {len(seedkids)}, dVal {fmt_ci(boot_ci(seedkids))}, share > 0 {100 * sum(x > 0 for x in seedkids) / len(seedkids):.0f} %")
        print(f"    children of any other parent: n {len(rest)}, dVal {fmt_ci(boot_ci(rest))}, share > 0 {100 * sum(x > 0 for x in rest) / len(rest):.0f} %")


full = [r for r in children if complete(r["stand"], r["arm"])]
summarize("ALL complete runs", full)
summarize("HotpotQA (binary, n=300)", [r for r in full if r["ds"] == "hotpot"])
summarize("HoVer (binary, n=300)", [r for r in full if r["ds"] == "hover"])
summarize("IFBench stand (fractional, n=300)", [r for r in full if r["ds"] == "ifbench" and r["stand"] != "replica"])
summarize("IFBench exact replication (their pipeline, minibatch 5, both arms, seed 1)", [r for r in full if r["stand"] == "replica"])
summarize("GLM reflection (GLM stand + replication)", [r for r in full if r["stand"] in ("glm", "replica")])
summarize("Luna reflection", [r for r in full if r["stand"] == "luna"])
summarize(
    "plain-GEPA-equivalent runs (Luna gepa x3, HoVer glitchmap arms x3, replication baseline)",
    [r for r in full if r["arm"] in ("gepa", "gepa-seed1") or (r["ds"] == "hover" and r["arm"].startswith("glitchmap"))],
)

comp = [r for r in rows if complete(r["stand"], r["arm"])]
tot_calls = sum(r["total_calls"] for r in comp)
val_rows = sum(r["nval"] * (r["accepted"] + 1) for r in comp)
acc_n = sum(r["accepted"] for r in comp)
wasted = sum(c["nval"] for c in full if c["dval"] <= 0)
nonleader = sum(c["nval"] for c in full if not c["improves_leader"])
offlin = sum(c["nval"] for c in full if not c["on_lineage"])
print(f"\nBUDGET over {len(comp)} complete runs: {tot_calls} metric calls; full validations {val_rows} rows ({100 * val_rows / tot_calls:.1f} %)")
print(f"  validations of children not better than their parent: {wasted} rows ({100 * wasted / tot_calls:.1f} % of all calls)")
print(f"  validations of children that did not become the leader: {nonleader} rows ({100 * nonleader / tot_calls:.1f} %)")
print(f"  validations of children outside the final best's ancestry: {offlin} rows ({100 * offlin / tot_calls:.1f} %)")
print(f"  proposals {sum(r['proposed'] for r in comp)}, accepted {acc_n}, gate pass rate {acc_n / sum(r['proposed'] for r in comp):.2f}; skipped minibatches {sum(r['skipped'] for r in comp)} of {sum(r['iters'] for r in comp)} iterations")
fr = sorted(r["frac_budget_at_best"] for r in comp)
print(f"  share of the budget spent when the final best was found: median {100 * fr[len(fr) // 2]:.0f} %, quartiles {100 * fr[len(fr) // 4]:.0f} / {100 * fr[3 * len(fr) // 4]:.0f} %")
(OUT / "r1_runs.json").write_text(json.dumps(rows, indent=1))
(OUT / "r1_children.json").write_text(json.dumps(children, indent=1))
