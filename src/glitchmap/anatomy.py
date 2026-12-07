"""anatomy - where an optimizer's gain sits, and how much of what it "fixed" a plain re-read also fixes.

Inputs are pass / fail reads per item: several reads of the SEED program (independent re-reads: separate runs or
cache-off reads), and reads of the optimized program(s). Items may be (task, row) pairs, to pool tasks.

  reread_share     of the seed failures the optimized program solves ("apparent fixes"), the share a re-read of the
                   seed solves too. Six-run panels: HotpotQA 0.35, HoVer 0.47, IFBench 0.58.
  gain_anatomy     the net gain mean(best) - mean(seed), split by how often the seed already solves the item: never,
                   sometimes (flaky), always. By default (holdout=True) each seed read is held out in turn: the
                   other reads bin the item and the held-out read gives the seed's mean, so the split is free of
                   regression to the mean. With holdout=False the same reads bin and measure the item: "never" rows
                   then gain and "always" rows lose even when nothing changed. S1 (8 RIDER tasks, six seed reads):
                   flaky share 0.67 with holdout=False, 0.45 [0.11, 0.73] held out (docs/round-r-data/s1_split_half.py).
  (docs/GLITCHMAP-NEXT-FABLE-20261205.md, section 3; docs/SCREENS.md, S1 and its correction)

Bootstrap intervals resample items. Pure Python + the standard library.
"""

from __future__ import annotations

import random
from collections.abc import Hashable, Mapping, Sequence
from math import comb

from .stats import quantile

ItemId = Hashable
Reads = Mapping[ItemId, Sequence[float]]


def _ok(rs: Sequence[float], pass_score: float) -> list[int]:
    return [int(r >= pass_score) for r in rs if r is not None]


def _items(seed: Reads, best: Reads, pass_score: float, min_seed: int):
    out = []
    for i, rs in seed.items():
        s = _ok(rs, pass_score)
        b = _ok(best.get(i, ()), pass_score)
        if len(s) >= min_seed and b:
            out.append((i, s, b))
    return out


def _boot(items, f, n_boot: int, seed: int):
    rng = random.Random(seed)
    n = len(items)
    vals = []
    for _ in range(n_boot):
        v = f([items[rng.randrange(n)] for _ in range(n)])
        if v == v:  # drop NaN
            vals.append(v)
    return (quantile(vals, 0.025), quantile(vals, 0.975)) if vals else (float("nan"), float("nan"))


def reread_share(
    seed: Reads, best: Reads, *, pass_score: float = 1.0, paired: bool = True, n_boot: int = 2000, rng_seed: int = 0
) -> dict:
    """Share of apparent fixes that a re-read of the seed also produces.

    For each failing seed read k of an item: apparent fix = the optimized read passes (read k of `best` when
    `paired` and the lists have the same length, i.e. run k's best program; else the mean over `best`), re-read fix =
    the mean pass of the OTHER seed reads. Needs >= 2 seed reads per item."""

    def sums(items):
        a = r = nf = 0.0
        for _, s, b in items:
            for k, x in enumerate(s):
                if x:
                    continue
                nf += 1
                a += b[k] if paired and len(b) == len(s) else sum(b) / len(b)
                others = s[:k] + s[k + 1 :]
                r += sum(others) / len(others)
        return a, r, nf

    def share(items):
        a, r, _ = sums(items)
        return r / a if a else float("nan")

    items = _items(seed, best, pass_score, 2)
    a, r, nf = sums(items)
    return {
        "items": len(items),
        "seed_fail_reads": int(nf),
        "best_solves": a / nf if nf else float("nan"),
        "reread_solves": r / nf if nf else float("nan"),
        "optimizer_share_pp": 100 * (a - r) / nf if nf else float("nan"),
        "reread_share": r / a if a else float("nan"),
        "reread_share_ci": _boot(items, share, n_boot, rng_seed),
    }


def _majority(p: float, k: int) -> float:
    return sum(comb(k, j) * p**j * (1 - p) ** (k - j) for j in range(k // 2 + 1, k + 1))


def gain_anatomy(
    seed: Reads,
    best: Reads,
    *,
    pass_score: float = 1.0,
    min_seed: int = 3,
    holdout: bool = True,
    n_boot: int = 2000,
    rng_seed: int = 0,
) -> dict:
    """Net gain mean(best) - mean(seed) split by the seed's pass rate on the item: 'never' (0), 'flaky' (strictly
    between), 'always' (1). Returns each bin's rows, seed / best means and share of the net gain, the flaky share's
    bootstrap interval, the net gain's interval, and the plug-in pass rate of a 3- and 5-read seed majority vote.

    holdout=True (default): each seed read is held out in turn; the other reads bin the item, the held-out read gives
    the seed's mean, and the assignments are averaged (rows are then fractional). This removes the regression to the
    mean that holdout=False has (one set of reads both bins and measures). Bins then rest on one read fewer, which moves
    a few truly flaky items to never / always. Needs >= 2 seed reads."""

    def mean(x):
        return sum(x) / len(x)

    def bin_of(s):
        p = mean(s)
        return "never" if p == 0 else ("always" if p == 1 else "flaky")

    def parts(s, b):  # (bin, gain, seed mean, weight)
        if not holdout:
            return [(bin_of(s), mean(b) - mean(s), mean(s), 1.0)]
        n = len(s)
        return [(bin_of(s[:j] + s[j + 1 :]), mean(b) - s[j], s[j], 1 / n) for j in range(n)]

    def net(items):
        return sum(w * g for _, s, b in items for _, g, _, w in parts(s, b)) / len(items) if items else float("nan")

    def flaky_share(items):
        ps = [p for _, s, b in items for p in parts(s, b)]
        tot = sum(w * g for _, g, _, w in ps)
        fl = sum(w * g for k, g, _, w in ps if k == "flaky")
        return fl / tot if tot > 0 else float("nan")

    items = _items(seed, best, pass_score, max(min_seed, 2 if holdout else 1))
    if not items:
        return {"items": 0}
    allp = [(p, b) for _, s, b in items for p in parts(s, b)]
    tot = sum(w * g for (_, g, _, w), _ in allp)
    bins = {}
    for name in ("never", "flaky", "always"):
        sel = [(p, b) for p, b in allp if p[0] == name]
        rows = sum(p[3] for p, _ in sel)
        bins[name] = {
            "rows": rows,
            "row_share": rows / len(items),
            "seed": sum(p[3] * p[2] for p, _ in sel) / rows if rows else float("nan"),
            "best": sum(p[3] * mean(b) for p, b in sel) / rows if rows else float("nan"),
            "gain_share": sum(p[3] * p[1] for p, _ in sel) / tot if tot else float("nan"),
        }
    never_solved_by_best = sum(1 for _, s, b in items if bin_of(s) == "never" and any(b))
    ps = [sum(s) / len(s) for _, s, _ in items]
    return {
        "items": len(items),
        "holdout": holdout,
        "seed_mean": sum(ps) / len(ps),
        "best_mean": sum(sum(b) / len(b) for _, _, b in items) / len(items),
        "net_gain": net(items),
        "net_gain_ci": _boot(items, net, n_boot, rng_seed),
        "bins": bins,
        "flaky_share": flaky_share(items),
        "flaky_share_ci": _boot(items, flaky_share, n_boot, rng_seed + 1),
        "never_rows_solved_by_best": never_solved_by_best,
        "seed_majority_3": sum(_majority(p, 3) for p in ps) / len(ps),
        "seed_majority_5": sum(_majority(p, 5) for p in ps) / len(ps),
    }
