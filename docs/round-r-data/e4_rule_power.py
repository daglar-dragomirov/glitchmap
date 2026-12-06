"""Rule power of node E4 (docs/SCREENS.md E4; standing rule of 2026-12-05): simulate the rule before paying for it.

E4 reads one saved program per optimizer (MIPROv2, SIMBA) twice per row on S1's 490 PARETO rows and reuses S1's six
seed reads; per optimizer it applies S1's rule with the held-out estimator. Compared with S1 (two GEPA programs, four
best reads per row) each optimizer has half the best reads, so its power is simulated here, per scenario as in
e3_rule_power.py (aa, null, effect, weak, s1like), with two best reads. The paper-level verdict is a function of the two
optimizers' verdicts (optpanel.paper_verdict); its probabilities are the products of the per-optimizer ones for
independent optimizers, printed for the combinations that matter.

    uv run --project . python docs/round-r-data/e4_rule_power.py <scenario> [n_sims]   (one process per scenario)
    uv run --project . python docs/round-r-data/e4_rule_power.py combine                (reads the per-scenario logs)
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "screens"), str(HERE)]

from e3_rule_power import ROWS  # noqa: E402
from optpanel import decide_opt, paper_verdict  # noqa: E402

C = {"pass_score": 1.0, "n_boot": 200, "flaky_lb": 0.40, "reread_lb": 0.20, "min_tasks": 4}
BEST_READS = 2


def panel(kind: str, rng):
    seed, best = {}, {}
    for ds, n in ROWS.items():
        for i in range(n):
            u = rng.random()
            p = 0.0 if u < 0.30 else (1.0 if u > 0.65 else rng.uniform(0.15, 0.85))
            q = p
            if kind == "null" and p == 0 and rng.random() < 0.30:
                q = 0.6
            elif kind == "effect":
                q = min(1.0, p + 0.25) if 0 < p < 1 else (0.5 if p == 0 and rng.random() < 0.05 else p)
            elif kind == "weak" and 0 < p < 1:
                q = min(1.0, p + 0.12)
            elif kind == "s1like":
                q = min(1.0, p + 0.045) if 0 < p < 1 else (0.5 if p == 0 and rng.random() < 0.08 else p)
            seed[(ds, i)] = [float(rng.random() < p) for _ in range(6)]
            best[(ds, i)] = [float(rng.random() < q) for _ in range(BEST_READS)]
    return seed, best


def verdict(seed, best) -> str:
    pos = 0
    for ds in ROWS:
        ks = [k for k in seed if k[0] == ds]
        pos += sum(sum(best[k]) / BEST_READS - sum(seed[k]) / 6 for k in ks) > 0
    return "NO ANSWER" if pos < C["min_tasks"] else decide_opt(seed, best, C)["verdict"]


if __name__ == "__main__":
    kind = sys.argv[1]
    if kind != "combine":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
        rng = random.Random(f"e4:{kind}")
        cnt = Counter(verdict(*panel(kind, rng)) for _ in range(n))
        (HERE / f"e4_rule_power_{kind}.json").write_text(json.dumps({"n": n, "counts": dict(cnt)}))
        print(kind, {k: f"{100 * v / n:.0f} %" for k, v in cnt.most_common()})
        sys.exit()
    dist = {}
    for k in ("aa", "null", "effect", "weak", "s1like"):
        d = json.loads((HERE / f"e4_rule_power_{k}.json").read_text())
        dist[k] = {v: c / d["n"] for v, c in d["counts"].items()}
        print(f"per optimizer, {k:7s} (n={d['n']}):", "  ".join(f"{v} {100 * p:.0f} %" for v, p in
              sorted(dist[k].items(), key=lambda x: -x[1])))  # fmt: skip
    for a, b in (("aa", "aa"), ("effect", "effect"), ("weak", "weak"), ("s1like", "s1like"), ("effect", "null"),
                 ("weak", "aa")):  # fmt: skip
        pv = Counter()
        for va, pa in dist[a].items():
            for vb, pb in dist[b].items():
                pv[paper_verdict({"mipro": va, "simba": vb})] += pa * pb
        print(f"paper level, MIPROv2 {a} / SIMBA {b}:", "  ".join(f"{v} {100 * p:.0f} %" for v, p in pv.most_common()))
