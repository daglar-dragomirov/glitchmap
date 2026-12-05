"""anatomy - where an optimizer's gain sits, and how much of what it "fixed" a plain re-read also fixes.

Inputs are pass / fail reads per item: several reads of the SEED program (independent re-reads: separate runs or
cache-off reads), and reads of the optimized program(s). Items may be (task, row) pairs, to pool tasks.

  reread_share     of the seed failures the optimized program solves ("apparent fixes"), the share a re-read of the
                   seed solves too. Six-run panels: HotpotQA 0.35, HoVer 0.47, IFBench 0.58.
  gain_anatomy     the net gain mean(best) - mean(seed), split by how often the seed already solves the item: never,
                   sometimes (flaky), always. Six-run panels: 61-71 % of the gain sits on the 27-45 % of rows the
                   seed solves sometimes, i.e. the optimizer mostly makes the program do reliably what it could do
                   sometimes. A pass / fail majority vote of the seed (plug-in) recovers almost none of it.
  (docs/GLITCHMAP-NEXT-FABLE-20261205.md, section 3; scripts docs/fable-20261205-next/y6*.py)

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
    seed: Reads, best: Reads, *, pass_score: float = 1.0, min_seed: int = 3, n_boot: int = 2000, rng_seed: int = 0
) -> dict:
    """Net gain mean(best) - mean(seed) split by the seed's own pass rate on the item: 'never' (0), 'flaky' (strictly
    between), 'always' (1). Returns each bin's rows, seed / best means and share of the net gain, the flaky share's
    bootstrap interval, the net gain's interval, and the plug-in pass rate of a 3- and 5-read seed majority vote."""

    def net(items):
        return sum(sum(b) / len(b) - sum(s) / len(s) for _, s, b in items) / len(items) if items else float("nan")

    def bin_of(s):
        p = sum(s) / len(s)
        return "never" if p == 0 else ("always" if p == 1 else "flaky")

    def flaky_share(items):
        tot = sum(sum(b) / len(b) - sum(s) / len(s) for _, s, b in items)
        fl = sum(sum(b) / len(b) - sum(s) / len(s) for _, s, b in items if bin_of(s) == "flaky")
        return fl / tot if tot > 0 else float("nan")

    items = _items(seed, best, pass_score, min_seed)
    if not items:
        return {"items": 0}
    tot = sum(sum(b) / len(b) - sum(s) / len(s) for _, s, b in items)
    bins = {}
    for name in ("never", "flaky", "always"):
        sel = [(s, b) for _, s, b in items if bin_of(s) == name]
        g = sum(sum(b) / len(b) - sum(s) / len(s) for s, b in sel)
        bins[name] = {
            "rows": len(sel),
            "row_share": len(sel) / len(items),
            "seed": sum(sum(s) / len(s) for s, _ in sel) / len(sel) if sel else float("nan"),
            "best": sum(sum(b) / len(b) for _, b in sel) / len(sel) if sel else float("nan"),
            "gain_share": g / tot if tot else float("nan"),
        }
    never_solved_by_best = sum(1 for _, s, b in items if bin_of(s) == "never" and any(b))
    ps = [sum(s) / len(s) for _, s, _ in items]
    return {
        "items": len(items),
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
