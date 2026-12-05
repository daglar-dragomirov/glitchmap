"""X3c: the re-roll null for P1, measured where independent re-reads exist.

The proposal screens PS0-PS4 (cache off, GLM 5.3 Flash task model on wafer/us) scored the same saved parent programs
on the same 60 PARETO rows in several nodes. Each pair of reads of one (program, row) is a pair of independent
rollouts of the SAME program. Rows are classed as P1 classed training rows, from the pooled solve rate of every
candidate of every saved GLM GEPA run on the task (dead <= 5 %, hard 5-50 %, easy > 50 %).

  re-roll rate = P(the same program passes the row at another read | it failed the row at this read)

P1's "repair rate" is P(the CHILD passes | the parent failed) with a fresh rollout of the child, so the re-roll
rate is its no-proposal baseline. Bootstrap over (program) clusters. No model call.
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

def val_rates(bench_key, bench):
    num = den = None
    for r in server_states():
        m = meta.get(r["name"], {})
        w = m.get("w", "glm-5.3-flash" if r["name"].startswith("loop/") else "?")
        if r["bench"] != bench or "glm" not in w or r["S"].shape[1] != len(uids[bench_key]): continue
        S = r["S"]; ok = ~np.isnan(S)
        a = np.where(ok, (S >= 1).astype(float), 0).sum(0); b = ok.sum(0)
        num = a if num is None else num + a; den = b if den is None else den + b
    return {u: (num[i] / den[i], int(den[i])) for i, u in enumerate(uids[bench_key]) if den[i] >= 6}

reads = defaultdict(lambda: defaultdict(list))   # ds -> (parent, uid) -> [score per node]
for node, ds, muts, scores, cfg in common.ps_nodes():
    if node == "PS5": continue           # Haiku task model
    for k, v in scores.items():
        if k.startswith("P"):
            for uid, s in v.items():
                reads[ds][(k, uid)].append(float(s))

for ds, bench in (("hotpot", "hotpotqa"),):
    rates = val_rates(ds, bench)
    cells = defaultdict(list)   # class -> (cluster, passed_at_other_read)
    brk = defaultdict(list)
    n_pairs = 0
    for (p, uid), ss in reads[ds].items():
        if len(ss) < 2 or uid not in rates: continue
        r = rates[uid][0]
        c = "dead" if r <= 0.05 else ("hard" if r <= 0.5 else "easy")
        for a in range(len(ss)):
            for b in range(len(ss)):
                if a == b: continue
                n_pairs += 1
                if ss[a] < 1: cells[c].append((p, ss[b] >= 1))
                else: brk[c].append((p, ss[b] < 1))
    progs = {p for (p, u), ss in reads[ds].items() if len(ss) >= 2}
    print(f"\n=== {ds}: {len(progs)} programs read >= 2 times on the 60 screen rows; ordered read pairs {n_pairs} ===")
    def boot(v, n=2000):
        by = defaultdict(list)
        for p, x in v: by[p].append(x)
        ks = list(by); rng = np.random.default_rng(0); out = []
        for _ in range(n):
            s = [x for k in rng.integers(0, len(ks), len(ks)) for x in by[ks[k]]]
            out.append(100 * np.mean(s))
        return 100 * np.mean([x for _, x in v]), float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))
    print(f"  {'row class':<10}{'rows':>5}  {'re-roll: fails, then passes at another read':<48}{'break: passes, then fails at another read'}")
    for c in ("dead", "hard", "easy"):
        nrows = len({u for (p, u), ss in reads[ds].items() if len(ss) >= 2 and u in rates and (("dead" if rates[u][0] <= 0.05 else ("hard" if rates[u][0] <= 0.5 else "easy")) == c)})
        a = boot(cells[c]) if cells[c] else (float('nan'),) * 3
        b = boot(brk[c]) if brk[c] else (float('nan'),) * 3
        print(f"  {c:<10}{nrows:>5}  {f'{a[0]:5.1f} % [{a[1]:4.1f}, {a[2]:4.1f}] (n {len(cells[c])})':<48}{b[0]:5.1f} % [{b[1]:4.1f}, {b[2]:4.1f}] (n {len(brk[c])})")
    allf = [x for c in cells for x in cells[c]]
    a = boot(allf); print(f"  {'all':<10}{'':>5}  {a[0]:5.1f} % [{a[1]:4.1f}, {a[2]:4.1f}] (n {len(allf)})")
    if cells["dead"] and cells["hard"]:
        d = np.mean([x for _, x in cells["dead"]]); h = np.mean([x for _, x in cells["hard"]])
        print(f"  ratio hard / dead of the re-roll rate: {h / d if d > 0 else float('inf'):.2f}   (P1's ratio of 'repair': 5.43 HotpotQA, 8.45 HoVer)")
print("\nP1 run 323267fc, 'repair' = child passes a row its parent failed: HotpotQA dead 6.62 %, hard 35.98 %, easy 55.56 %; HoVer 3.24 / 27.36 / 57.58 %")
