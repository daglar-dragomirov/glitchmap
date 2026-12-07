"""E7 (R5 of docs/GLITCHMAP-NEXT-FABLE-20261205.md) before the run: the history half of the rule is a replay of saved
data ($0), and the rule's power against AdaMAST-like competitors is simulated here.

Tasks: BIRD, LCB, GPQA, NatPlan (new) and ToolHop, BFCL (N3). Fate unit = (row, saved GLM GEPA run) where the run's
seed fails the row; outcome = the run's best program solves it; history = the row's solve rate over every candidate of
the OTHER saved runs (fatetools.stats, leave-one-run-out). Primary set ("matched rows", fixed in R5): rows the fresh
base fails at least twice in three reads. Before the run the fresh reads are not known; S1's six fresh seed reads stand
in (fails >= 4 of 6). Dead tier = history rate <= 5 %.

Rule (R5, fixed): HOLDS AT N iff on the matched rows, pooled over tasks, bootstrap over (task, row) clusters,
  AUC(history) - AUC(AdaMAST) has a lower bound > 0, and AUC(history) without the dead tier has a lower bound > 0.5.
Competitors simulated for AdaMAST's per-row score (mean distinct codes, sign: fewer codes = more fixable):
  null    unrelated to the outcome (N3: AUC 0.49)
  weak    a weak real signal, AUC about 0.60
  equal   as informative as the history rate (rate + noise of the same order): the rule must then fail

    uv run --project . python docs/round-r-data/e7_history_replay.py [n_sims]
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "screens")]

import fatetools  # noqa: E402
from fatejudge import q  # noqa: E402


def auc(score: list[float], y: list[int]) -> float:
    """Rank AUC (Mann-Whitney with mid-ranks), equal to fatejudge.auc, O(n log n)."""
    n1 = sum(y)
    n0 = len(y) - n1
    if not n1 or not n0:
        return float("nan")
    order = sorted(range(len(score)), key=lambda i: score[i])
    ranks = [0.0] * len(score)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and score[order[j + 1]] == score[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    r1 = sum(r for r, t in zip(ranks, y, strict=True) if t)
    return (r1 - n1 * (n1 + 1) / 2) / (n1 * n0)

TASKS = {"bird": 50, "lcb": 80, "gpqa": 45, "natplan": 50, "toolhop": 50, "bfcl": 49}
fatetools.BENCH.update({k: k for k in TASKS})
DEAD = 0.05


def s1_fails(ds: str) -> dict[int, int]:
    f: dict[int, int] = {}
    for x in (ROOT / "docs" / "round-r-data" / "s1" / ds / "reads.jsonl").read_text(encoding="utf-8").splitlines():
        o = json.loads(x)
        if o["prog"] == "seed":
            f[o["row"]] = f.get(o["row"], 0) + (o["score"] < 1.0)
    return f


def pairs_of(ds: str, n: int) -> list[tuple[int, float, int]]:
    runs = fatetools.saved_runs(ds, n)
    out = []
    for k, R in enumerate(runs):
        cand = [row for j, S in enumerate(runs) if j != k for row in S]
        means = [sum(row) / n for row in R]
        best = max(range(len(R)), key=lambda c: means[c])
        for i in range(n):
            if R[0][i] < 1.0:
                out.append((i, sum(1.0 if row[i] >= 1 else 0.0 for row in cand) / len(cand), int(R[best][i] >= 1.0)))
    return out


def boot(clusters, keys, score_of, n_boot, rng):
    def a(ks, f):
        ps = [p for k in ks for p in clusters[k]]
        return auc([f(p) for p in ps], [p[2] for p in ps])

    pt = a(keys, score_of)
    bs = [a([keys[rng.randrange(len(keys))] for _ in keys], score_of) for _ in range(n_boot)]
    return pt, q(bs, 0.025), q(bs, 0.975)


def main(n_sims: int = 200) -> None:
    clusters, allc = {}, {}
    for ds, n in TASKS.items():
        fails = s1_fails(ds)
        ps = pairs_of(ds, n)
        m = [p for p in ps if fails.get(p[0], 0) >= 4]
        nd = {p[0] for p in m if p[1] > DEAD}
        print(f"{ds:8s} runs {len(fatetools.saved_runs(ds, n))} pairs {len(ps)} matched {len(m)} rows {len({p[0] for p in m})}"
              f" non-dead rows {len(nd)}  AUC(history) matched {auc([p[1] for p in m], [p[2] for p in m]):.3f}")  # fmt: skip
        for p in ps:
            allc.setdefault((ds, p[0]), []).append(p)
        for p in m:
            clusters.setdefault((ds, p[0]), []).append(p)
    keys = sorted(clusters)
    nd_keys = [k for k in keys if clusters[k][0][1] > DEAD]
    rng = random.Random(0)
    print(f"pooled matched: {sum(len(v) for v in clusters.values())} pairs, {len(keys)} rows, {len(nd_keys)} non-dead rows")
    print("AUC(history) matched [95 %%]: %.3f [%.3f, %.3f]" % boot(clusters, keys, lambda p: p[1], 2000, rng))
    print("AUC(history) matched, no dead tier: %.3f [%.3f, %.3f]" % boot(clusters, nd_keys, lambda p: p[1], 2000, rng))
    print("(all rows, not the primary set) AUC(history): %.3f [%.3f, %.3f]" % boot(allc, sorted(allc), lambda p: p[1], 1000, rng))

    # rule power: AdaMAST score per row, simulated
    def holds(comp_of_row, srng):
        def a(ks):
            ps = [p for k in ks for p in clusters[k]]
            y = [p[2] for p in ps]
            return auc([p[1] for p in ps], y), auc([comp_of_row[k] for k in ks for _ in clusters[k]], y)

        diffs, nd = [], []
        for _ in range(400):
            ks = [keys[srng.randrange(len(keys))] for _ in keys]
            h, c = a(ks)
            diffs.append(h - c)
        for _ in range(400):
            ks = [nd_keys[srng.randrange(len(nd_keys))] for _ in nd_keys]
            ps = [p for k in ks for p in clusters[k]]
            nd.append(auc([p[1] for p in ps], [p[2] for p in ps]))
        return q(diffs, 0.025) > 0 and q(nd, 0.025) > 0.5

    for name in ("null", "weak", "equal"):
        hit = 0
        for s in range(n_sims):
            srng = random.Random(f"{name}:{s}")
            comp = {}
            for k in keys:
                y = sum(p[2] for p in clusters[k]) / len(clusters[k])
                if name == "null":
                    comp[k] = srng.random()
                elif name == "weak":
                    comp[k] = 0.35 * y + srng.random()
                else:
                    comp[k] = clusters[k][0][1] + srng.gauss(0, 0.02)
            hit += holds(comp, srng)
        print(f"rule power, competitor {name:5s}: HOLDS AT N {hit / n_sims:.3f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
