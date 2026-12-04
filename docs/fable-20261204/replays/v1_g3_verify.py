"""V1: recompute the G3 headline numbers from the saved GEPA states and result.json (run 3a31316f); test the confounds.

Run (from docs/fable-20261204/replays): python v1_g3_verify.py > ../out/v1_g3_verify.txt
"""
import math
from collections import Counter

import numpy as np
from fmlib import g3g4, server_states

from glitchmap.integrations.gepa_control import MapEvaluationPolicy

D = g3g4()
ST = {s["name"]: s for s in server_states() if s["name"].startswith("loop/")}
cfg = D["g3/node"]
print("node.json:", {k: cfg[k] for k in cfg if k in ("map_top", "map_audit", "map_budget_fraction", "seed", "threads", "datasets", "n_dev")})
print()


class State:  # the two attributes MapEvaluationPolicy reads
    def __init__(self, s):
        S = s["S"]
        self.prog_candidate_val_subscores = [
            {i: float(S[c, i]) for i in range(S.shape[1]) if not np.isnan(S[c, i])} for c in range(len(S))
        ]
        self.parent_program_for_candidate = [[p] for p in s["parents"]]


def per1000(k, full_first, n, rows, overhead):
    return 1000 * k / (n * full_first + rows * (k + 1 - full_first) + overhead * k)


def sel_share(s):
    """Iterations (once >= 6 candidates exist) in which a warm candidate (0, 1, 2) was selected as parent."""
    k, w, t = 1, 0, 0
    for e in s["trace"]:
        if k >= 6:
            t += 1
            w += int(e[0] in (0, 1, 2))
        if e[4] not in (-1, None):
            k = e[4] + 1
    return w, t


for ds in ("hotpot", "hover"):
    P, M = ST[f"loop/{ds}/plain/gepa"], ST[f"loop/{ds}/map/gepa"]
    rp, rm = D[f"g3/{ds}/plain"], D[f"g3/{ds}/map"]
    n = M["n_val"]
    SM = M["S"]
    reads = (~np.isnan(SM)).sum(1)
    late = [c for c in range(len(SM)) if reads[c] < n]
    print(f"===== {ds} =====")
    print(f"map: candidates {len(SM)} (result {rm['candidates']}), rows read per candidate {sorted(Counter(reads.tolist()).items())}")
    print(f"  rows per later candidate {reads[late].mean() / n:.4f} (result {rm['rows_per_later_candidate']})   total evals {M['total']} (result {rm['metric_calls']})  budget {rm['budget']}")
    val_rows = int(reads.sum())
    mb_calls = M["total"] - val_rows
    it = M["trace"]
    acc = sum(1 for e in it if e[4] not in (-1, None))
    skipped = sum(1 for e in it if e[3] is None)
    print(f"  validation rows {val_rows} ({100 * val_rows / M['total']:.1f} % of calls), minibatch calls {mb_calls}; iterations {len(it)}, accepted {acc}, skipped-perfect {skipped}")
    Sp = P["S"]
    val_rows_p = int((~np.isnan(Sp)).sum())
    itp = P["trace"]
    accp = sum(1 for e in itp if e[4] not in (-1, None))
    skp = sum(1 for e in itp if e[3] is None)
    print(f"plain: candidates {len(Sp)}, total evals {P['total']}, validation rows {val_rows_p} ({100 * val_rows_p / P['total']:.1f} %), minibatch calls {P['total'] - val_rows_p}; iterations {len(itp)}, accepted {accp}, skipped-perfect {skp}")
    vm, vp = 1000 * (len(SM) - 1) / M["total"], 1000 * (len(Sp) - 1) / P["total"]
    print(f"  validated per 1000 calls: map {vm:.3f} plain {vp:.3f} ratio {vm / vp:.3f}  (result: {rm['validated_per_1000_calls']} / {rp['validated_per_1000_calls']})")
    disc = P["disc"]
    k_same = sum(1 for d in disc if d <= M["total"]) - 1
    print(f"  plain at the map run's own call count ({M['total']}): {k_same} validated -> {1000 * k_same / M['total']:.3f} per 1000; ratio {vm / (1000 * k_same / M['total']):.3f}")
    k = len(SM) - 1
    o_m = mb_calls / k
    o_p = (P["total"] - val_rows_p) / (len(Sp) - 1)
    print(f"  proposal overhead per validated candidate: map {o_m:.1f} calls, plain {o_p:.1f} calls (minibatch calls of accepted, rejected and skipped proposals)")
    plain_rate = per1000(len(Sp) - 1, len(Sp), n, 0, o_p)
    for warm in (3, 1):
        r_own = per1000(k, warm, n, 138, o_m) / plain_rate
        r_eq = per1000(k, warm, n, 138, o_p) / plain_rate
        r_inf = (n + o_p) / (138 + o_p)
        print(f"  ratio implied by the design with {warm} full reads then 138 rows, {k} validated: {r_own:.3f} at the map arm's own overhead; {r_eq:.3f} at the plain arm's overhead; asymptote (infinitely long run) {r_inf:.3f}")
    pol = MapEvaluationPolicy(top=cfg["map_top"], audit=cfg["map_audit"], warm=3, seed=cfg["seed"])
    est = pol.estimates(State(M))
    aud = rm["audit"]
    errs = []
    for c in aud["candidates"]:
        e_saved, f = aud["estimates"][str(c)], aud["full"][str(c)]
        flag = "" if abs(est[c] - e_saved) < 6e-5 else "  <-- replayed estimate differs"
        if c in late:
            errs.append(e_saved - f)
        note = "" if c in late else "(read in full in-run: excluded from rmse)"
        print(f"    cand {c:>2} rows {reads[c]:>3} est(saved) {e_saved:.4f} est(replayed) {est[c]:.4f} full {f:.4f} err {100 * (e_saved - f):+.2f} {note}{flag}")
    print(f"  audit: n {len(errs)}  rmse {100 * math.sqrt(sum(e * e for e in errs) / len(errs)):.3f} (result {aud['rmse_pp']})  bias {100 * sum(errs) / len(errs):+.3f} (result {aud['bias_pp']})  MAE {100 * sum(abs(e) for e in errs) / len(errs):.3f}")
    base = [est[M["parents"][c]] - aud["full"][str(c)] for c in aud["candidates"] if c in late]
    print(f"  baseline 'child = its parent's estimate, no row read' on the same audited candidates: rmse {100 * math.sqrt(sum(e * e for e in base) / len(base)):.3f} bias {100 * sum(base) / len(base):+.3f}")
    top3 = sorted(est, key=lambda i: -est[i])[:3]
    top5 = sorted(est, key=lambda i: -est[i])[:5]
    print(f"  top3 by estimate {top3}; top5 {top5}; audited {aud['candidates']}; real_top3 among completed {aud['real_top3']}; returned {rm['picks']}")
    raw = np.nanmean(SM, axis=1)
    am = int(np.argmax(raw))
    print(f"  raw mean over read rows (= GEPAResult.val_aggregate_scores): warm {np.round(raw[:3], 3).tolist()}, later candidates mean {raw[late].mean():.3f} max {raw[late].max():.3f}")
    print(f"  GEPAResult.best_idx (argmax of the raw mean) = candidate {am} (map estimate {est[am]:.4f}); policy.get_best_program = {max(est, key=lambda i: (est[i], reads[i]))} (estimate {max(est.values()):.4f})")
    wm, tm = sel_share(M)
    wp, tp = sel_share(P)
    print(f"  parent selection once >= 6 candidates exist: a warm candidate (0/1/2) is selected in {wm}/{tm} = {100 * wm / max(1, tm):.0f} % of map iterations vs {wp}/{tp} = {100 * wp / max(1, tp):.0f} % of plain iterations")
    front = Counter()
    for i in range(n):
        col = SM[:, i]
        mx = np.nanmax(col)
        for c in range(len(SM)):
            if not np.isnan(col[c]) and col[c] == mx:
                front[c] += 1
    rows_only_warm = int(((~np.isnan(SM[3:])).sum(0) == 0).sum())
    print(f"  rows never read by any later candidate: {rows_only_warm} of {n}; per-row front membership at the end: warm {[front[c] for c in range(3)]}, later candidates mean {np.mean([front[c] for c in late]):.0f} max {max(front[c] for c in late)}")
    frontp = Counter()
    for i in range(n):
        col = Sp[:, i]
        mx = np.nanmax(col)
        for c in range(len(Sp)):
            if col[c] == mx:
                frontp[c] += 1
    print(f"  plain run, same statistic: first three {[frontp[c] for c in range(3)]}, later candidates mean {np.mean([frontp[c] for c in range(3, len(Sp))]):.0f} max {max(frontp[c] for c in range(3, len(Sp)))}")
    dev = {**rp["dev"], **rm["dev"]}
    vb = {**rp["val_best"], **rm["val_best"]}
    se = {k2: 100 * math.sqrt(v * (1 - v) / 300) for k2, v in dev.items()}
    print("  DEV300:", {k2: f"{100 * v:.1f} (binomial se {se[k2]:.1f})" for k2, v in dev.items()})
    print("  val -> DEV change of each pick: " + ", ".join(f"{k2} {100 * (dev[k2] - vb[k2]):+.1f}" for k2 in dev))
    print()
