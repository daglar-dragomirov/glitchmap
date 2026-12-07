"""S1's gain anatomy without regression to the mean ($0, from S1's saved reads).

glitchmap.anatomy.gain_anatomy bins an item by the seed's pass rate over its reads and measures the seed's mean with
the SAME reads. Items binned "never" then look improved and items binned "always" look regressed even when nothing
changed (regression to the mean); the net gain is unaffected, its split by bin is not. Here the bin comes from K of
the six seed reads and the seed's mean from the other 6 - K, averaged over every choice of the K reads. The best
programs' four reads (two runs x two reads) are used whole. K = 5 (leave one out) is the headline: its bins are
closest to S1's six-read bins; smaller K bins on fewer reads and moves truly flaky rows into never / always, which
lowers the flaky share for a reason unrelated to the optimizer (K = 3, 4 are printed as the sensitivity). A null check
runs K = 3 with one held-out seed read standing in for "best": its bins must show no gain.

    uv run --no-project python docs/round-r-data/s1_split_half.py
"""

from __future__ import annotations

import itertools
import json
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = ["aime", "bfcl", "bird", "gpqa", "lcb", "livebench", "natplan", "toolhop"]
BINS = ("never", "flaky", "always")
K = 5


def load():
    items = []
    for ds in TASKS:
        r = defaultdict(lambda: defaultdict(list))
        for x in (HERE / "s1" / ds / "reads.jsonl").read_text(encoding="utf-8").splitlines():
            o = json.loads(x)
            r[o["uid"]][o["prog"]].append((o["read"], float(o["score"]) >= 1.0))
        for p in r.values():
            seed = [v for _, v in sorted(p["seed"])]
            best = [v for k in ("best0", "best1") for _, v in sorted(p.get(k, []))]
            if len(seed) == 6 and best:
                items.append((ds, seed, best))
    return items


def bin_of(reads):
    k = sum(reads)
    return "never" if k == 0 else ("always" if k == len(reads) else "flaky")


def contrib(items, k=K, null=False):
    """Per-bin contribution to the net gain (share of rows x mean gain): bin from k seed reads, the seed's mean from the
    rest, averaged over every choice of the k reads. null (k = 3 only): one held-out read stands in for best."""
    c = dict.fromkeys(BINS, 0.0)
    subsets = list(itertools.combinations(range(6), k))
    for _, s, b in items:
        for idx in subsets:
            a = [s[i] for i in idx]
            m = [s[i] for i in range(6) if i not in idx]
            if null:
                g = sum(m[j] - (sum(m) - m[j]) / (len(m) - 1) for j in range(len(m))) / len(m)
            else:
                g = sum(b) / len(b) - sum(m) / len(m)
            c[bin_of(a)] += g / len(subsets)
    return {key: v / len(items) for key, v in c.items()}


def boot(items, f, n=2000, seed=0):
    rng = random.Random(seed)
    vals = sorted(v for v in (f([items[rng.randrange(len(items))] for _ in items]) for _ in range(n)) if v == v)
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def share(items, b="flaky", k=K):
    c = contrib(items, k)
    tot = sum(c.values())
    return c[b] / tot if tot > 0 else float("nan")


def gross_share(items, b="flaky", k=K):
    c = contrib(items, k)
    pos = sum(v for v in c.values() if v > 0)
    return max(c[b], 0) / pos if pos > 0 else float("nan")


def main():
    items = load()
    print(f"items {len(items)} (8 tasks); bins from K = {K} seed reads, seed mean from the rest")
    for label, sub in [("pooled", items), ("pooled without ToolHop", [i for i in items if i[0] != "toolhop"])]:
        c = contrib(sub)
        net = sum(c.values())
        print(f"{label:24s} net {100 * net:+.2f} pp | " + " | ".join(f"{b} {100 * c[b]:+.2f} pp" for b in BINS))
        lo, hi = boot(sub, share)
        glo, ghi = boot(sub, gross_share)
        print(f"{'':24s} flaky share of net {share(sub):.2f} [{lo:.2f}, {hi:.2f}]; "
              f"flaky share of gross positive {gross_share(sub):.2f} [{glo:.2f}, {ghi:.2f}]")  # fmt: skip
        for k in (3, 4):
            print(f"{'':24s} sensitivity, bins from {k} reads: flaky share of net {share(sub, k=k):.2f}")
        cn = contrib(sub, k=3, null=True)
        print(f"{'':24s} null (a seed read as 'best'): " + " | ".join(f"{b} {100 * cn[b]:+.2f} pp" for b in BINS))
    for ds in TASKS:
        c = contrib([i for i in items if i[0] == ds])
        print(f"  {ds:10s} net {100 * sum(c.values()):+6.2f} | " + " | ".join(f"{b} {100 * c[b]:+6.2f}" for b in BINS))


if __name__ == "__main__":
    main()
