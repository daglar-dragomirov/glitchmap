"""E13: the proposed module (../proposed/taskmap.py) on real matrices, leave-one-run-out, and a smoke test of its
GEPA batch sampler. Portable plan + paired James-Stein estimate; candidates 1.. scored (only the seed is read in full).

Run: python e13_taskmap_module_check.py > ../out/e13_taskmap_module_check.txt
"""
import json
import math
import random
import sys
from types import SimpleNamespace

import numpy as np
from fmlib import H, server_states

sys.path.insert(0, str(H / "proposed"))
from taskmap import TaskMap, crossfit_leader, make_fixability_sampler  # noqa: E402

meta = json.loads((H / "data" / "run_meta.json").read_text())
allr = [r for r in server_states() if not r["name"].startswith("loop/")]
allr = [r for r in allr if len(r["S"]) >= 8 and not np.isnan(r["S"]).any()]
tot_se = tot_n = 0.0
for bench in ("hotpotqa", "hover", "ifbench", "livebench"):
    sub = [r for r in allr if r["bench"] == bench and (meta.get(r["name"]) or {}).get("w", "glm").startswith("glm")]
    n = sub[0]["n_val"]
    sub = [r for r in sub if r["n_val"] == n]
    items = list(range(n))
    se = cnt = bias = rows = cover = 0.0
    hon = []
    for k, r in enumerate(sub):
        tm = TaskMap()
        for j, x in enumerate(sub):
            if j != k:
                for row in x["S"]:
                    tm.observe_many("val", dict(enumerate(row)), run=x["name"])
        S = r["S"]
        est = {0: dict(enumerate(S[0]))}
        rng = random.Random(k)
        for c in range(1, len(S)):
            p = r["parents"][c]
            p = 0 if p is None or p >= c else p
            read_ids, aud = tm.plan("val", items, audit=0.15, rng=rng)
            e = tm.paired_estimate(items, {i: S[c][i] for i in read_ids}, est[p], aud)
            est[c] = e.vector
            err = e.mean - S[c].mean()
            se += err * err
            bias += err
            cnt += 1
            rows += len(read_ids) / n
            lo, hi = e.interval()
            cover += lo - 1e-12 <= S[c].mean() <= hi + 1e-12
        hon.append(crossfit_leader(S.tolist(), reps=5))
    tot_se += se
    tot_n += cnt
    h = np.array(hon)
    print(f"{bench:<10} {len(sub):>2} runs: rows read {100 * rows / cnt:.1f} %  rmse {100 * math.sqrt(se / cnt):.2f} pp  bias {100 * bias / cnt:+.2f}  95 % interval covers the full read in {100 * cover / cnt:.0f} % of candidates;  "
          f"leader: apparent {100 * h[:, 1].mean():.2f}, cross-fitted {100 * h[:, 0].mean():.2f}")
print(f"pooled rmse {100 * math.sqrt(tot_se / tot_n):.2f} pp over {int(tot_n)} candidates")

# smoke test of the sampler with a fake loader/state: no dead row may appear once the map knows them
tm = TaskMap()
for i in range(30):
    for _ in range(8):
        tm.observe("train", i, 0.0 if i < 6 else 1.0)
loader = SimpleNamespace(all_ids=lambda: list(range(30)), __len__=lambda: 30)


class L:
    def all_ids(self):
        return list(range(30))

    def __len__(self):
        return 30


s = make_fixability_sampler(tm, 3, seed=1)
seen = [i for it in range(40) for i in s.next_minibatch_ids(L(), SimpleNamespace(i=it))]
print(f"sampler smoke test: {len(seen)} ids drawn, dead ids among them {sum(1 for i in seen if i < 6)}, distinct non-dead ids {len(set(seen))} of 24")
