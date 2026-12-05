"""Reproduce N1's per-task numbers with the library's `glitchmap.referee` (no model call).

Data: docs/round-n-data/n1/<task>.jsonl (the judge reads of run 930b3ef4), the fates (experiments/screens/data/
gepa_fates.json) and the history tiers (fatejudge.row_rates over the RIDER saved runs), exactly as N1 built them.
Run: uv run python docs/round-n-data/reproduce_with_referee.py
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments" / "screens"))
import fatejudge as fj  # noqa: E402

from glitchmap.referee import Rollout, referee  # noqa: E402

fates_all = json.loads((REPO / "experiments/screens/data/gepa_fates.json").read_text(encoding="utf-8"))["fates"]
for ds in ("hotpot", "hover", "ifbench"):
    rows = [json.loads(x) for x in (REPO / f"docs/round-n-data/n1/{ds}.jsonl").read_text(encoding="utf-8").splitlines()]
    ok = [r for r in rows if all(x is not None for x in r["reads"])]
    rollouts = [Rollout(r["id"], r["score"] >= 1.0, r["reads"][0], r["reads"][1]) for r in ok]
    rates = fj.row_rates(ds)
    tiers = {r["id"]: fj.cls(rates.get(r["id"])) for r in ok}
    fates = {}
    for r in ok:
        v = str(r["id"])
        for run in fates_all[ds]:
            sd = run["seed"].get(v)
            if sd is not None and sd < 1.0:
                fates.setdefault(r["id"], []).append(int(run["best"].get(v, 0.0) >= 1.0))
    rep = referee(rollouts, fates=fates, tiers=tiers, rates=rates, n_boot=2000)
    node = json.loads((REPO / f"docs/round-n-data/n1/{ds}.result.json").read_text(encoding="utf-8"))
    print(f"== {ds}\n{rep.summary()}")
    print(f"   node N1: false-fire {node['false_fire'][0]}  eps2 class {node['eps2_class']}  AdaMAST "
          f"{node['eps2_adamast']}  diff CI {node['diff_ci']}  certified {node['codes_passing_all']}")
    disc = [v for v in rep.codes.values() if v.criteria["lift"]]
    print(f"   codes with lift lower bound > 0: {len(disc)} of {len(rep.codes)}")
    for v in sorted(disc, key=lambda v: -v.lift):
        k = "-" if v.kappa is None else f"{v.kappa:.2f} [{v.kappa_ci[0]:.2f}, {v.kappa_ci[1]:.2f}]"
        print(f"     {v.code[:50]:50s} fires {v.fires_fail}/{v.fires_pass}  lift {v.lift:+.3f} "
              f"[{v.lift_ci[0]:+.3f}, {v.lift_ci[1]:+.3f}]  pass-fire {v.pass_fire:.1%}  kappa {k}  "
              f"misses {[c for c, ok in v.criteria.items() if ok is False]}")
