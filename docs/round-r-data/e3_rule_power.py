"""Rule power of node E3 (docs/SCREENS.md E3; standing rule of 2026-12-05): simulate the rule before paying for it.

E3 is S1's panel out of sample: the eight answering S1 tasks, DEV rows (as many per task as S1's PARETO rows, 490),
seed x 6, best x 4 (two runs x 2), S1's decision rule with the held-out estimator (holdout=True). Per row the seed's
true pass probability is 0 / uniform 0.15-0.85 / 1 at 30 / 35 / 35 % (as s1_rule_power.py). Scenarios:
  aa       best = seed (the in-sample gain does not transfer at all)        -> NO ANSWER expected, GENERAL rare
  null     the gain sits on never rows (30 % of them go to 0.6)             -> GENERAL rare
  effect   D1's size: flaky rows +0.25, 5 % of never rows to 0.5            -> GENERAL likely
  weak     half of D1: flaky rows +0.12                                     -> reported
  s1like   S1's measured size: +0.04 overall, about half on flaky rows       -> reported (flaky +0.045, 8 % of never
           rows to 0.5)
Also checks rereadpanel.extras on S1's own reads used as both samples (the shrinkage must be 0).

    uv run --no-project python docs/round-r-data/e3_rule_power.py [n_sims]
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "screens")]

from rereadpanel import decide, extras, load_reads  # noqa: E402

ROWS = {"aime": 45, "bfcl": 49, "bird": 50, "gpqa": 45, "lcb": 80, "livebench": 121, "natplan": 50, "toolhop": 50}
C = {"pass_score": 1.0, "n_boot": 300, "flaky_lb": 0.40, "reread_lb": 0.20, "min_tasks": 4, "holdout": True}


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
            best[(ds, i)] = [float(rng.random() < q) for _ in range(4)]
    return seed, best


def verdict(seed, best) -> str:
    pos = 0
    for ds in ROWS:
        ks = [k for k in seed if k[0] == ds]
        pos += sum(sum(best[k]) / 4 - sum(seed[k]) / 6 for k in ks) > 0
    return "NO ANSWER" if pos < C["min_tasks"] else decide(seed, best, C)["verdict"]


if __name__ == "__main__":
    import random

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    for kind in ("aa", "null", "effect", "weak", "s1like"):
        rng = random.Random(f"e3:{kind}")
        cnt = Counter(verdict(*panel(kind, rng)) for _ in range(n))
        print(f"{kind:8s}", "  ".join(f"{k} {100 * v / n:.0f} %" for k, v in cnt.most_common()))
    s, b = load_reads(str(ROOT / "docs" / "round-r-data" / "s1"), list(ROWS))
    e = extras(s, b, s, b, {**C, "n_boot": 500})
    rates = {k: round(v, 3) if isinstance(v, float) else v for k, v in e["rates_out"].items()}
    print("extras on S1 as both samples: in", round(e["in_gain"], 4), "out", round(e["out_gain"], 4))
    print("  shrinkage", round(e["shrinkage"], 4), [round(x, 4) for x in e["shrinkage_ci"]], "rates", rates)
    fl = e["insample_heldout_flaky_share_ci"]
    print("  pooled flaky", round(e["pooled_heldout_flaky_share"], 3), "in-sample held-out flaky",
          round(e["insample_heldout_flaky_share"], 3), [round(x, 2) for x in fl])  # fmt: skip
