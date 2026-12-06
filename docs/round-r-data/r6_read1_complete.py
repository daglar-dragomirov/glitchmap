"""R6 on the full read 1 ($0). The proxy's $15 cap stopped R6's second judge read after 98 of 200 traces, so the
node's own result block has 98 rollouts with both reads (13 fail / 85 pass) instead of 44 / 156.

glitchmap.referee computes criteria (i) lift, (ii) pass-fire and the fire count on read 1 only; read 2 enters only
through (iii) test-retest kappa, which is one more condition a code must meet. So a code that fails (i), (ii) or the
fire count on the full read 1 cannot be certified, whatever read 2 says. This script runs the referee on all traces
with a read 1 (retest left out, so (iii) is untested) and lists the codes that pass (i), (ii) and the fire count:
these are the only codes read 2 could still certify. It also reports read 1's pass-fire with R6's bootstrap.

    uv run --no-project python docs/round-r-data/r6_read1_complete.py
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from glitchmap.referee import Rollout, referee  # noqa: E402

rows = [json.loads(x) for x in (HERE / "r6" / "judgments.jsonl").read_text(encoding="utf-8").splitlines() if x]
rs = [Rollout(100 + r["i"], r["passed"], r["a2"][0], None) for r in rows if r["a2"][0] is not None]
both = sum(1 for r in rows if None not in r["a2"])
rep = referee(rs, n_boot=2000, seed=0)
n_pass = sum(r.passed for r in rs)
fires = sum(1 for r in rs if r.passed and r.codes)
rng = random.Random(0)
p = fires / n_pass
bs = sorted(sum(rng.random() < p for _ in range(n_pass)) / n_pass for _ in range(2000))
print(f"traces {len(rows)}; read 1 present {len(rs)} ({len(rs) - n_pass} fail / {n_pass} pass); both reads {both}")
print(f"read-1 pass-fire {p:.3f} (bootstrap lower bound {bs[int(0.025 * len(bs))]:.3f}); "
      f"fail-fire {rep.fail_fire_any:.3f}")  # fmt: skip
open_codes = []
for code, v in sorted(rep.codes.items(), key=lambda kv: -(kv[1].fires_fail + kv[1].fires_pass)):
    ok = v.criteria["lift"] and v.criteria["pass_fire"] and v.criteria["fires"]
    if ok:
        open_codes.append(code)
    if v.fires_fail + v.fires_pass >= 5 or ok:
        failed = [k for k in ("lift", "pass_fire", "fires") if not v.criteria[k]]
        print(f"  {code:6s} {v.fires_fail:3d} fail / {v.fires_pass:3d} pass  lift {v.lift:+.3f} "
              f"[{v.lift_ci[0]:+.3f}, {v.lift_ci[1]:+.3f}]  pass-fire {v.pass_fire:.1%}  "
              f"fails {failed or 'none: only kappa can decide'}")  # fmt: skip
print("codes read 2 could still certify:", open_codes or "none")
