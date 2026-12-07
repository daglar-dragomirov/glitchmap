"""D3.2: where MORPHEN's gain over the optimizer's program sits - new capability or stabilization?

Inputs, all saved ($0):
  MORPHEN  per-item rows of the 1.0 / 1.1 forms (rider-4d docs/fable-morphen-inputs-20261203/morphen/research/
           rows-dev-cells.jsonl.gz): per item the scores of the three forms (rigid = the optimizer's program,
           assembled, liquid) and hashed answer keys. MORPHEN's 1.0 item rule (liveness -> vote -> fallback,
           docs/morphen-final-replays/common.py `pick`) has no fitted parameter, so its PARETO rows are not in-sample.
  S1       six fresh reads of the SEED program on the same PARETO rows (docs/round-r-data/s1/<ds>/reads.jsonl).
Per item: gain = score(MORPHEN's pick) - score(rigid). Items are binned by the seed's pass rate over its six reads:
never (0), flaky (between), always (6 of 6). Cells: seed-0 GEPA / MIPROv2 / SIMBA on the eight S1 tasks.
Also: gain on items the rigid program fails ("rescues") and on items it passes ("regressions"), per bin.

Limits: 1.0 / 1.1 forms (not 1.2); PARETO rows only (the only rows S1 re-read); pass = score >= 1.

    uv run --no-project python docs/round-r-data/d32_morphen_anatomy.py [path to rider-4d]
"""

from __future__ import annotations

import ast
import gzip
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RIDER = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("C:/projects/rider-4d")
ROWS = RIDER / "docs/fable-morphen-inputs-20261203/morphen/research/rows-dev-cells.jsonl.gz"
TASKS = ["aime", "bfcl", "bird", "gpqa", "lcb", "livebench", "natplan", "toolhop"]
FORMS = ("rigid", "liquid", "assembled")
FALLBACK = ("assembled", "rigid", "liquid")


def pick(keys: dict) -> str:
    """MORPHEN 1.0 item rule, as docs/morphen-final-replays/common.py (no checker data in these rows)."""
    alive = [f for f in FORMS if keys.get(f) is not None]
    groups = defaultdict(list)
    for f in alive:
        groups[keys[f]].append(f)
    big = max(groups.values(), key=len) if groups else []
    if len(big) >= 2:
        return "assembled" if "assembled" in big else big[0]
    for f in FALLBACK:
        if f in alive:
            return f
    return "assembled"


def lit(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def seed_bins() -> dict[str, str]:
    out = {}
    for ds in TASKS:
        reads = defaultdict(list)
        for x in (HERE / "s1" / ds / "reads.jsonl").read_text(encoding="utf-8").splitlines():
            o = json.loads(x)
            if o["prog"] == "seed":
                reads[o["uid"]].append(float(o["score"]) >= 1.0)
        for uid, rs in reads.items():
            p = sum(rs) / len(rs)
            out[uid] = "never" if p == 0 else ("always" if p == 1 else "flaky")
    return out


def boot(items, f, n=4000, seed=7):
    rng = random.Random(seed)
    vals = [f([items[rng.randrange(len(items))] for _ in items]) for _ in range(n)]
    vals = sorted(v for v in vals if v == v)  # a resample with no net gain has no share: dropped
    if not vals:
        return float("nan"), float("nan")
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def main():
    bins = seed_bins()
    items = []  # (ds, opt, bin, gain, rigid_pass)
    with gzip.open(ROWS, "rt", encoding="utf-8") as fh:
        lines = list(fh)
    for x in lines:
        r = json.loads(x)
        if r["role"] != "PARETO" or r["ds"] not in TASKS or r["opt"] not in ("gepa", "mipro", "simba"):
            continue
        if r["uid"] not in bins:
            continue
        keys, scores = lit(r["keys"]), lit(r["scores"])
        f = pick(keys)
        s = {k: (0.0 if scores.get(k) is None else float(scores[k])) for k in FORMS}
        items.append((r["ds"], r["opt"], bins[r["uid"]], (s[f] >= 1) - (s["rigid"] >= 1), s["rigid"] >= 1))
    print(f"items {len(items)} (task x optimizer x PARETO row)")

    def share(sub, b):
        tot = sum(i[3] for i in sub)
        return sum(i[3] for i in sub if i[2] == b) / tot if tot else float("nan")

    def summary(sub, label):
        tot = sum(i[3] for i in sub)
        line = f"{label:22s} n {len(sub):4d}  gain {100 * tot / len(sub):+5.2f} pp"
        ci = boot(sub, lambda s: 100 * sum(i[3] for i in s) / len(s))
        line += f" [{ci[0]:+.2f}, {ci[1]:+.2f}]"
        for b in ("never", "flaky", "always"):
            sb = [i for i in sub if i[2] == b]
            res = sum(1 for i in sb if i[3] > 0)
            reg = sum(1 for i in sb if i[3] < 0)
            line += f" | {b} {len(sb)} rows: +{res} / -{reg}"
        if tot > 0:
            fl = boot(sub, lambda s: share(s, "flaky") if sum(i[3] for i in s) > 0 else float("nan"))
            line += f" | flaky share {share(sub, 'flaky'):.2f} [{fl[0]:.2f}, {fl[1]:.2f}]"
        return line

    print(summary(items, "pooled"))
    for opt in ("gepa", "mipro", "simba"):
        print(summary([i for i in items if i[1] == opt], f"  {opt}"))
    for ds in TASKS:
        sub = [i for i in items if i[0] == ds]
        if sub:
            print(summary(sub, f"  {ds}"))
    # where do rescues (rigid fails, MORPHEN passes) and regressions sit, as shares of all rescues / regressions
    res = [i for i in items if i[3] > 0]
    reg = [i for i in items if i[3] < 0]
    for name, sub in (("rescues", res), ("regressions", reg)):
        c = {b: sum(1 for i in sub if i[2] == b) for b in ("never", "flaky", "always")}
        print(f"{name:12s} {len(sub):4d}: " + "  ".join(f"{b} {v} ({v / max(1, len(sub)):.0%})" for b, v in c.items()))
    rows = {b: sum(1 for i in items if i[2] == b) for b in ("never", "flaky", "always")}
    print("row shares   " + "  ".join(f"{b} {v / len(items):.0%}" for b, v in rows.items()))


if __name__ == "__main__":
    main()
