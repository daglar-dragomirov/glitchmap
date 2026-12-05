"""D6, step 2: glitchmap.referee on MAD's MAST annotations against the recovered outcomes (docs/SCREENS.md D6).

One judge read per trace, so criterion (iii) is untestable; the rule uses lift, pass-fire and the fire count.

    uv run --no-project python docs/round-d6/d6_referee.py
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from glitchmap.referee import Rollout, referee  # noqa: E402

MIN_N, MIN_FIRES, MAX_PF, LIFT_FLOOR, DEP_PF, PF_LB = 20, 8, 0.05, 0.10, 0.15, 0.10


def auc(score, y):
    pos = [s for s, t in zip(score, y, strict=True) if t]
    neg = [s for s, t in zip(score, y, strict=True) if not t]
    if not pos or not neg:
        return float("nan")
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def main():
    rows = [json.loads(x) for x in (HERE / "mad_outcomes.jsonl").read_text(encoding="utf-8").splitlines() if x]
    out = {}
    for cfg in sorted({r["cfg"] for r in rows}):
        sub = [r for r in rows if r["cfg"] == cfg]
        rs = [Rollout(i, r["passed"], r["codes"], None) for i, r in enumerate(sub)]
        rep = referee(rs, n_boot=2000, seed=0)
        n_pass, n_fail = rep.n_pass, rep.n_fail
        fires = sum(1 for r in rs if r.passed and r.codes)
        pf = fires / n_pass if n_pass else float("nan")
        rng = random.Random(0)
        bs = sorted(sum(rng.random() < pf for _ in range(n_pass)) / n_pass for _ in range(2000)) if n_pass else [pf]
        lo = bs[int(0.025 * len(bs))]
        fail = [int(not r.passed) for r in rs]
        tracking = [k for k, v in rep.codes.items()
                    if v.fires_fail + v.fires_pass >= MIN_FIRES and v.pass_fire <= MAX_PF and v.lift_ci[0] >= LIFT_FLOOR]  # fmt: skip
        if n_pass < MIN_N or n_fail < MIN_N:
            verdict = "DESCRIPTIVE (fewer than 20 passes or failures)"
        elif tracking:
            verdict = "CONTRADICTS"
        elif pf >= DEP_PF and lo >= PF_LB:
            verdict = "SUPPORTS"
        else:
            verdict = "UNINFORMATIVE"
        res = {"n_pass": n_pass, "n_fail": n_fail, "pass_fire_any": pf, "pass_fire_any_lb": lo,
               "fail_fire_any": rep.fail_fire_any,
               "auc_any_code": auc([float(bool(r.codes)) for r in rs], fail),
               "auc_n_codes": auc([float(len(r.codes)) for r in rs], fail),
               "tracking_codes": tracking, "verdict": verdict,
               "codes": {k: {"fires_fail": v.fires_fail, "fires_pass": v.fires_pass, "lift": round(v.lift, 4),
                             "lift_ci": [round(x, 4) for x in v.lift_ci], "pass_fire": round(v.pass_fire, 4)}
                         for k, v in rep.codes.items()}}  # fmt: skip
        out[cfg] = res
        print(f"{cfg}: {n_fail} fail / {n_pass} pass  any-code pass-fire {pf:.1%} (lb {lo:.1%}), fail-fire "
              f"{rep.fail_fire_any:.1%}, AUC any {res['auc_any_code']:.2f} n-codes {res['auc_n_codes']:.2f}  "
              f"-> {verdict}")  # fmt: skip
        for k, v in sorted(rep.codes.items(), key=lambda kv: -(kv[1].fires_fail + kv[1].fires_pass)):
            if v.fires_fail + v.fires_pass >= 3:
                print(f"   {k:5s} {v.fires_fail:3d} fail / {v.fires_pass:3d} pass  lift {v.lift:+.3f} "
                      f"[{v.lift_ci[0]:+.3f}, {v.lift_ci[1]:+.3f}]  pass-fire {v.pass_fire:.1%}")  # fmt: skip
    (HERE / "d6_referee.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
