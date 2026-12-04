"""E8: what instruction search cannot fix, and whether a different kind of intervention can.

Join by item id:
  * the candidates x items matrices of the RIDER-4D GEPA runs (instruction search with GLM 5.3 Flash; all runs of one
    benchmark read the same validation rows, `data/pareto_uids.json` gives their order), and
  * MORPHEN's per-item scores of three *forms* of one optimized program on the same rows
    (PeachTrees/research/stage0-20261203/data/pf11_items.jsonl, role PARETO): `rigid` (the program as optimized),
    `liquid` and `assembled` (inference-time restructurings), for programs optimized by GEPA, MIPROv2 and SIMBA.

Questions:
  1. alignment check: does the joined order make sense (correlation of the GEPA pool's solve rate with `rigid`)?
  2. rows no GEPA candidate of any run ever solved: are they also failed by MIPROv2- and SIMBA-optimized programs
     (item property, optimizer-independent), and do the structural forms solve them?
  3. the same for contested and always-solved rows.

Run: python e8_frontier_bridge.py > ../out/e8_frontier_bridge.txt
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from fmlib import H, server_states

PF = Path(r"C:\projects\PeachTrees\research\stage0-20261203\data\pf11_items.jsonl")
uids = json.loads((H / "data" / "pareto_uids.json").read_text())
meta = json.loads((H / "data" / "run_meta.json").read_text())
KEY = {"hotpotqa": "hotpot", "hover": "hover", "aime": "aime", "bird": "bird", "gpqa": "gpqa", "natplan": "natplan", "toolhop": "toolhop"}

forms = defaultdict(dict)  # (ds, opt) -> uid -> sc
for line in open(PF, encoding="utf-8"):
    r = json.loads(line)
    if r["role"] == "PARETO":
        forms[(r["ds"], r["opt"])][r["u"]] = r["sc"]

runs = [r for r in server_states() if not r["name"].startswith("loop/")]
runs = [r for r in runs if len(r["S"]) >= 5 and not np.isnan(r["S"]).any()]
rng = np.random.default_rng(0)


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d else float("nan")


def ci(k, n):
    """Wilson 95 % interval for k successes of n."""
    if n == 0:
        return "   -"
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{100 * p:5.1f} % [{100 * max(0, c - h):4.1f}, {100 * min(1, c + h):5.1f}] ({k}/{n})"


tot = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # class -> column -> [k, n]
for bench, key in KEY.items():
    sub = [r for r in runs if r["bench"] == bench and r["n_val"] == len(uids[key]) and (meta.get(r["name"]) or {}).get("w", "glm-5.3-flash").startswith("glm") or
           (r["bench"] == bench and r["n_val"] == len(uids[key]) and r["name"] not in meta)]
    if not sub:
        print(f"{bench}: no GEPA matrices with {len(uids[key])} rows\n")
        continue
    allS = np.vstack([r["S"] for r in sub])
    rate = (allS >= 1).mean(0)
    u = uids[key]
    cells = {opt: forms.get((bench, opt)) for opt in ("gepa", "mipro", "simba")}
    cells = {k: v for k, v in cells.items() if v}
    have = [i for i, x in enumerate(u) if all(x in v for v in cells.values())]
    print(f"===== {bench}: {len(sub)} GEPA runs, {len(allS)} candidates, {len(u)} rows; form data for optimizers {sorted(cells)}; joined rows {len(have)}")
    if len(have) < 10:
        print("  join failed\n")
        continue
    idx = np.array(have)
    for opt, v in cells.items():
        rig = np.array([v[u[i]]["rigid"] for i in have], dtype=float)
        sh = np.mean([corr(rate[idx], rng.permutation(rig)) for _ in range(200)])
        print(f"  alignment: correlation of the GEPA pool's solve rate with the {opt}-optimized program's score {corr(rate[idx], rig):.2f} (shuffled rows {sh:+.2f})")
    cls = {"never solved by any GEPA candidate": rate[idx] == 0, "solved by < 5 %": rate[idx] < 0.05,
           "contested (5-95 %)": (rate[idx] >= 0.05) & (rate[idx] <= 0.95), "solved by > 95 %": rate[idx] > 0.95}
    for cname, m in cls.items():
        n = int(m.sum())
        if n == 0:
            print(f"  {cname}: 0 rows")
            continue
        print(f"  {cname}: {n} rows ({100 * n / len(idx):.1f} %)")
        for opt, v in cells.items():
            sc = [v[u[i]] for i, mm in zip(have, m) if mm]
            for col in ("rigid", "liquid", "assembled"):
                k = sum(1 for s in sc if (s.get(col) or 0) >= 1)
                tot[cname][f"{opt}:{col}"][0] += k
                tot[cname][f"{opt}:{col}"][1] += n
            k_any = sum(1 for s in sc if max((s.get(c) or 0) for c in ("rigid", "liquid", "assembled")) >= 1)
            k_str = sum(1 for s in sc if max((s.get(c) or 0) for c in ("liquid", "assembled")) >= 1)
            tot[cname][f"{opt}:any structural form"][0] += k_str
            tot[cname][f"{opt}:any structural form"][1] += n
            print(f"    {opt:<6} program solves: rigid {ci(sum(1 for s in sc if (s.get('rigid') or 0) >= 1), n)};  liquid or assembled {ci(k_str, n)};  any of the three {ci(k_any, n)}")
        # any optimizer, any form
        k_all = sum(1 for i, mm in zip(have, m) if mm and max(max((v[u[i]].get(c) or 0) for c in ("rigid", "liquid", "assembled")) for v in cells.values()) >= 1)
        print(f"    any optimizer, any form: {ci(k_all, n)}")
        tot[cname]["any optimizer, any form"][0] += k_all
        tot[cname]["any optimizer, any form"][1] += n
    print()

print("===== pooled over benchmarks (item-cells) =====")
for cname, cols in tot.items():
    print(cname)
    for col, (k, n) in cols.items():
        print(f"    {col:<28} {ci(k, n)}")
