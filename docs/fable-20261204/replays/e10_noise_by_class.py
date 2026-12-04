"""E10: where does the rerun noise of a full read live?

The seed program is evaluated once per run on the same validation rows. Its per-row variance across runs is rerun
noise (sampling of the task model). Rows are classed by the pooled solve rate of all NON-seed candidates of all runs
(never solved / under 5 % / contested 5-95 % / over 95 %). If the noise sits in the contested rows, a second read of
those rows buys more than a first read of the settled ones.

Run: python e10_noise_by_class.py > ../out/e10_noise_by_class.txt
"""
import json
import math

import numpy as np
from fmlib import H, server_states

meta = json.loads((H / "data" / "run_meta.json").read_text())
allr = [r for r in server_states() if not r["name"].startswith("loop/")]
allr = [r for r in allr if len(r["S"]) >= 5 and not np.isnan(r["S"]).any()]
for bench in ("hotpotqa", "hover", "ifbench", "livebench"):
    sub = [r for r in allr if r["bench"] == bench and (meta.get(r["name"]) or {}).get("w", "glm").startswith("glm")]
    n = sub[0]["n_val"]
    sub = [r for r in sub if r["n_val"] == n]
    seeds = np.array([r["S"][0] >= 1 for r in sub], dtype=float)
    med = np.median(seeds.mean(1))
    keep = np.abs(seeds.mean(1) - med) < 0.08
    seeds = seeds[keep]
    pool = np.vstack([r["S"][1:] >= 1 for r in sub]).astype(float)
    rate = pool.mean(0)
    v = seeds.var(0, ddof=1)                      # per-row rerun variance of the seed program
    tot = v.sum()
    print(f"{bench}: {len(seeds)} evaluations of the seed program, {len(pool)} other candidates, {n} rows; rerun sd of a full mean {100 * math.sqrt(tot) / n:.2f} pp")
    cls = {"never solved by the pool": rate == 0, "solved by < 5 %": (rate > 0) & (rate < 0.05), "contested 5-95 %": (rate >= 0.05) & (rate <= 0.95), "solved by > 95 %": rate > 0.95}
    for name, m in cls.items():
        print(f"   {name:<26} rows {100 * m.mean():5.1f} %   share of the rerun variance {100 * v[m].sum() / tot:5.1f} %   seed solves {100 * seeds[:, m].mean():5.1f} %")
    c = cls["contested 5-95 %"]
    f = c.mean()
    # design B: contested rows read twice, the other rows read once -> cost (1 + f) passes; design C: contested twice, others not read
    sd_a = math.sqrt(tot) / n
    sd_b = math.sqrt(v[c].sum() / 2 + v[~c].sum()) / n
    sd_c = math.sqrt(v[c].sum() / 2) / n
    k = 1 + f
    print(f"   one full read: rerun sd {100 * sd_a:.2f} pp at cost 1.00 pass;  contested rows twice + others once: {100 * sd_b:.2f} pp at cost {k:.2f};  "
          f"contested rows twice, settled rows not read: {100 * sd_c:.2f} pp at cost {2 * f:.2f} (plus the error of imputing settled rows: seed's rerun variance there is {100 * math.sqrt(v[~c].sum()) / n:.2f} pp)")
    # equal cost: r reads of contested rows only, r = 1 / f
    print(f"   equal cost (1.00 pass spent only on contested rows, {1 / f:.2f} reads each): rerun sd {100 * math.sqrt(v[c].sum() * f) / n:.2f} pp\n")
