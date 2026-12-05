"""X3d: on a row that candidates disagree on, how much of the disagreement is the program and how much is the dice?

Same data as X3c (PS0-PS4, cache off, GLM 5.3 Flash on wafer/us: 15-22 saved parent programs, each read 2-5 times
on the same 60 PARETO rows).
  d_within  = P(two reads of the SAME program on a row disagree)       (re-roll noise only)
  d_between = P(reads of two DIFFERENT programs on the row disagree)   (noise + program)
  flaky share = d_within / d_between: 1.0 means the row is a coin that no program controls;
  0.0 means the outcome is fully decided by the program.
Classes for HotpotQA from the carried map (all saved GLM GEPA candidates): dead <= 5 %, hard 5-50 %, easy > 50 %;
"contested" = 5-95 %. No model call.
"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "fable-20261204" / "replays"))
sys.path.insert(0, str(H.parent / "rethink-replays"))
from fmlib import server_states
import common
D = H.parent / "fable-20261204" / "data"
meta = json.loads((D / "run_meta.json").read_text())
uids = json.loads((D / "pareto_uids.json").read_text())

def val_rates(key, bench):
    num = den = None
    for r in server_states():
        m = meta.get(r["name"], {})
        w = m.get("w", "glm-5.3-flash" if r["name"].startswith("loop/") else "?")
        if r["bench"] != bench or "glm" not in w or r["S"].shape[1] != len(uids[key]): continue
        S = r["S"]; ok = ~np.isnan(S)
        a = np.where(ok, (S >= 1).astype(float), 0).sum(0); b = ok.sum(0)
        num = a if num is None else num + a; den = b if den is None else den + b
    return {u: num[i] / den[i] for i, u in enumerate(uids[key]) if den[i] >= 6}

reads = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))   # ds -> uid -> program -> [pass]
for node, ds, muts, scores, cfg in common.ps_nodes():
    if node == "PS5": continue
    for k, v in scores.items():
        if k.startswith("P"):
            for uid, s in v.items():
                reads[ds][uid][k].append(float(s) >= 1)

def decomp(rows):
    w_num = w_den = b_num = b_den = 0
    for uid in rows:
        progs = reads_ds[uid]
        ks = [k for k in progs if len(progs[k]) >= 2]
        for k in ks:
            x = progs[k]
            for a in range(len(x)):
                for b in range(a + 1, len(x)):
                    w_den += 1; w_num += x[a] != x[b]
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                for xa in progs[ks[i]]:
                    for xb in progs[ks[j]]:
                        b_den += 1; b_num += xa != xb
    return w_num / max(1, w_den), b_num / max(1, b_den), w_den

for ds, bench in (("hotpot", "hotpotqa"), ("ifbench", None)):
    reads_ds = reads[ds]
    print(f"\n=== {ds}: {len(reads_ds)} rows ===")
    # pool pass rate from the PS reads themselves (for the class-free view)
    pool = {u: np.mean([np.mean(v) for v in reads_ds[u].values()]) for u in reads_ds}
    groups = {"all rows": list(reads_ds)}
    groups["PS pool rate 0"] = [u for u in pool if pool[u] == 0]
    groups["PS pool rate (0, 0.5]"] = [u for u in pool if 0 < pool[u] <= 0.5]
    groups["PS pool rate (0.5, 1)"] = [u for u in pool if 0.5 < pool[u] < 1]
    groups["PS pool rate 1"] = [u for u in pool if pool[u] == 1]
    if bench:
        rates = val_rates(ds, bench)
        groups["map: dead (<= 5 %)"] = [u for u in reads_ds if u in rates and rates[u] <= 0.05]
        groups["map: hard (5-50 %)"] = [u for u in reads_ds if u in rates and 0.05 < rates[u] <= 0.5]
        groups["map: easy (> 50 %)"] = [u for u in reads_ds if u in rates and rates[u] > 0.5]
        groups["map: contested (5-95 %)"] = [u for u in reads_ds if u in rates and 0.05 < rates[u] < 0.95]
        groups["map: settled (>= 95 %)"] = [u for u in reads_ds if u in rates and rates[u] >= 0.95]
    print(f"  {'rows':<26}{'n rows':>7}{'d_within':>10}{'d_between':>11}{'flaky share':>13}")
    for name, rows in groups.items():
        if not rows: continue
        dw, db, n = decomp(rows)
        print(f"  {name:<26}{len(rows):>7}{100*dw:>9.1f}%{100*db:>10.1f}%{(dw/db if db else float('nan')):>13.2f}")
    # row-bootstrap interval for the flaky share on the rows that are not unanimous
    mixed = [u for u in pool if 0 < pool[u] < 1]
    rng = np.random.default_rng(0); bs = []
    for _ in range(300):
        s = [mixed[i] for i in rng.integers(0, len(mixed), len(mixed))]
        dw, db, _ = decomp(s)
        if db: bs.append(dw / db)
    dw, db, _ = decomp(mixed)
    print(f"  rows with any disagreement in the PS pool: {len(mixed)}; flaky share {dw/db:.2f} [{np.quantile(bs, 0.025):.2f}, {np.quantile(bs, 0.975):.2f}] (bootstrap over rows)")
