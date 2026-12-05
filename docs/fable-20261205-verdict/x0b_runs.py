"""List the saved GEPA runs (bench, model, provider, budget, candidates, best val). No model call."""
import gzip, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fable-20261204" / "replays"))
from fmlib import server_states
D = Path(__file__).resolve().parent.parent / "fable-20261204" / "data"
meta = json.loads((D / "run_meta.json").read_text())
rs = server_states()
print(len(rs))
for r in sorted(rs, key=lambda r: (str(r["bench"]), r["name"])):
    m = meta.get(r["name"], {})
    S = r["S"]
    full = ~np.isnan(S).any(1)
    best = np.nanmax(np.where(full, np.nanmean(S, 1), np.nan)) if full.any() else float("nan")
    print(f"{str(r['bench']):<10} {r['run']} {r['name'][:62]:<62} w={m.get('w','?'):<14} p={m.get('p','?'):<18} B={m.get('budget','?')!s:<6} K={len(S):>3} n={S.shape[1]:>3} full={int(full.sum()):>3} total={r['total']} best={100*best:.2f} seed={100*np.nanmean(S[0]):.2f} tr={len(r['trace'])}")
