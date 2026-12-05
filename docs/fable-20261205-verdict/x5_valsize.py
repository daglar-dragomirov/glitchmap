"""X5: does the accuracy of the validation estimate matter for which program is returned?

Honest selection replay on every saved GLM GEPA run with 300 validation rows read in full and >= 10 candidates.
Rows are split at random into a selection half A (150) and an evaluation half B (150), 200 splits per run.
The returned program is the argmax over all candidates of the mean on
  full A (150 rows) | a random subset of A of m rows | the "contested" rows of A as a carried map would know them
  (5-95 % solved by the candidates of the OTHER runs of the task; rows without history count as contested)
and is scored on B, which no selection rule saw. Reported: mean B score of the pick minus the B score of the
full-A pick (regret, pp), and the size of the subset. No model call.
"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "fable-20261204" / "replays"))
from fmlib import server_states
meta = json.loads((H.parent / "fable-20261204" / "data" / "run_meta.json").read_text())
runs = []
for r in server_states():
    m = meta.get(r["name"], {})
    w = m.get("w", "glm-5.3-flash" if r["name"].startswith("loop/") else "?")
    if "glm" not in w or r["S"].shape[1] != 300 or np.isnan(r["S"]).any() or len(r["S"]) < 10: continue
    if "agent" in r["name"] or "rider" in r["name"]: continue
    runs.append(r)
by = defaultdict(list)
for r in runs: by[r["bench"]].append(r)
print("runs: " + ", ".join(f"{b} x{len(v)}" for b, v in sorted(by.items())))
rng = np.random.default_rng(0)
sizes = (10, 20, 35, 50, 75, 100)
res = defaultdict(list); nrows = defaultdict(list)
for bench, rs in by.items():
    for k, r in enumerate(rs):
        S = r["S"]
        others = [x["S"] for j, x in enumerate(rs) if j != k]
        if others:
            P = np.concatenate([(o >= 1).astype(float) for o in others], 0)
            rate = P.mean(0); contested = (rate > 0.05) & (rate < 0.95)
        else:
            contested = np.ones(300, bool)
        for _ in range(200):
            perm = rng.permutation(300); A, B = perm[:150], perm[150:]
            b = S[:, B].mean(1)
            ref = b[np.argmax(S[:, A].mean(1))]
            res[(bench, "oracle on B (not attainable)")].append(100 * (b.max() - ref))
            for m in sizes:
                sub = A[:m]
                res[(bench, f"random {m:>3} rows")].append(100 * (b[np.argmax(S[:, sub].mean(1))] - ref))
            c = A[contested[A]]
            nrows[bench].append(len(c))
            res[(bench, "carried-map contested rows of A")].append(100 * (b[np.argmax(S[:, c].mean(1))] - ref) if len(c) else 0.0)
            sub = A[:len(c)]
            res[(bench, "random, same count as contested")].append(100 * (b[np.argmax(S[:, sub].mean(1))] - ref) if len(c) else 0.0)
            res[(bench, "seed program (no search)")].append(100 * (b[0] - ref))
for bench in sorted(by):
    print(f"\n=== {bench}: {len(by[bench])} runs; contested rows of the 150-row half: {np.mean(nrows[bench]):.0f} ({100*np.mean(nrows[bench])/150:.0f} %) ===")
    print("  B score of the pick minus B score of the pick made on all 150 rows of A (pp); negative = worse program returned")
    for key in ["seed program (no search)"] + [f"random {m:>3} rows" for m in sizes] + ["carried-map contested rows of A", "random, same count as contested", "oracle on B (not attainable)"]:
        v = np.array(res[(bench, key)])
        # bootstrap over runs: 200 splits per run in order
        per_run = v.reshape(len(by[bench]), 200).mean(1)
        bs = [per_run[rng.integers(0, len(per_run), len(per_run))].mean() for _ in range(2000)]
        print(f"  {key:<36}{v.mean():+7.2f}  [{np.quantile(bs, 0.025):+.2f}, {np.quantile(bs, 0.975):+.2f}]")
