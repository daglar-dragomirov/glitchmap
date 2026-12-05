"""X6: how large could the fixability sampler's effect on a whole GEPA run be, before running it?

Baseline: the G3 plain runs (3a31316f), i.e. the very runs P5a / P5b were compared with. Training-row classes from
the map P5 used (taskmap_<ds>_p2.json; dead <= 5 % solved of >= 6 observations, hard 5-50 %).
For every iteration: metric calls it cost (3 parent rollouts, 3 child rollouts if a proposal was made, the full
validation read if the child was accepted), and whether every failure the parent showed was on a dead row.
The sampler can at most return the calls of the "all failures dead" iterations to the rest of the search.
Budget curve: best-so-far PARETO score against calls, in the full-budget GLM runs of the task. No model call.
"""
import json, math, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "fable-20261204" / "replays"))
from fmlib import server_states
T = H.parent.parent / "experiments" / "screens" / "data"
meta = json.loads((H.parent / "fable-20261204" / "data" / "run_meta.json").read_text())
runs = server_states()

for ds, bench in (("hotpot", "hotpotqa"), ("hover", "hover")):
    tm = json.loads((T / f"taskmap_{ds}_p2.json").read_text())
    cls = {}
    for row in tm["stats"]["train"]:
        item, n, solved = row[0], row[1], row[2]
        if n >= 6:
            r = solved / n
            cls[int(item)] = "dead" if r <= 0.05 else ("hard" if r <= 0.5 else "easy")
    r = next(x for x in runs if x["name"] == f"loop/{ds}/plain/gepa")
    n_val = r["S"].shape[1]
    tot = dead_calls = n_prop = n_alldead = acc = acc_alldead = skipped = 0
    rows = dead_rows = hard_rows = 0
    for t in r["trace"]:
        p, ids, old, new, child = t
        if old is None: continue
        c = 3
        fails = [cls.get(i, "unknown") for i, o in zip(ids, old) if o < 1]
        rows += len(ids); dead_rows += sum(cls.get(i) == "dead" for i in ids); hard_rows += sum(cls.get(i) == "hard" for i in ids)
        if new is None:
            skipped += 1; tot += c; continue
        c += 3; n_prop += 1
        accepted = child is not None and 0 <= child < len(r["S"])
        if accepted: c += n_val; acc += 1
        alldead = bool(fails) and all(f == "dead" for f in fails)
        if alldead:
            n_alldead += 1; dead_calls += c; acc_alldead += accepted
        tot += c
    print(f"=== {ds}: G3 plain, {len(r['S'])} candidates, {r['total']} metric calls recorded ===")
    print(f"  minibatch rows {rows}: dead {100*dead_rows/rows:.1f} %, hard {100*hard_rows/rows:.1f} %  (P5 result blocks: dead 5.9 % / 8.5 %, hard 22 % / 34 %)")
    print(f"  iterations with a proposal {n_prop}, accepted {acc} ({100*acc/n_prop:.0f} %); skipped (perfect minibatch) {skipped}")
    print(f"  proposals whose every shown failure is on a dead row: {n_alldead} ({100*n_alldead/n_prop:.1f} %), accepted {acc_alldead}")
    print(f"  calls spent by those proposals: {dead_calls} of {tot} reconstructed = {100*dead_calls/tot:.1f} % of the budget")
    print(f"  calls spent on full validation of accepted children: {acc*n_val} = {100*acc*n_val/tot:.1f} % of the budget")
    share = dead_calls / tot
    # budget curve of the same run: best-so-far at 50 % and 100 % of the calls
    disc = r["disc"]; means = r["S"].mean(1)
    half = max(means[k] for k in range(len(means)) if disc[k] <= 0.5 * r["total"])
    full = means.max()
    print(f"  this run: best PARETO at 50 % of the calls {100*half:.2f}, at 100 % {100*full:.2f}  -> +{100*(full-half):.2f} pp per doubling (selection-optimistic)")
    slopes = []
    for x in runs:
        m = meta.get(x["name"], {})
        if x["bench"] != bench or np.isnan(x["S"]).any() or len(x["S"]) < 15: continue
        if not (x["name"].startswith("loop/") or (m.get("w") == "glm-5.3-flash" and m.get("budget", 0) >= 6000)): continue
        mm = x["S"].mean(1); dd = x["disc"]
        h = max(mm[k] for k in range(len(mm)) if dd[k] <= 0.5 * x["total"])
        slopes.append(100 * (mm.max() - h))
    print(f"  second-half gain in {len(slopes)} full-budget GLM runs of the task: mean +{np.mean(slopes):.2f} pp (min {min(slopes):.2f}, max {max(slopes):.2f})")
    for sl in (np.mean(slopes),):
        print(f"  => upper bound of the sampler's effect on the best PARETO score: {sl:.2f} x log2(1 + {share:.3f}) = +{sl*math.log2(1+share):.2f} pp")
    print(f"     (P5 ADOPT required a mean of +1.0 pp; run-to-run sd of a difference is 2.4-3.0 pp, see X4)")
