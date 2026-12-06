"""$0 checks on saved data, requested by the venue review (docs/GLITCHMAP-VENUE-FABLE-20261206.md, gaps 5, 6, 10,
11, 13).

No model calls. Inputs: N1 / N3 / R1 / R2 / R6b judgments (docs/round-n-data, docs/round-r-data/{r1,r2,r6b}), the
G5 / G5r signature results (experiments/screens/data/g5), the base traces (results/xm-20261130/tax/<ds>), S1's reads.

  1  threshold sensitivity: certified codes per (task, arm) as pass-fire <= 5 / 10 / 15 % and kappa LB >= 0.6 / 0.4
  2  power per task: certification_power for a real code (sensitivity 0.30, pass-fire 0.02, kappa 0.87 and 0.74)
  3  positive control off the selection half: G5 / G5r signatures were written from half A and selected on half B of
     their own split; here each is re-certified on half A only (rows the LM may have seen in a contrast batch, never
     used for selection)
  4  self-consistency from S1: one seed read vs a majority of 3 / 5 seed reads vs one read of GEPA's best program
  5  re-read as rates: apparent-fix rate, re-read fix rate, their difference (the fix rate a re-read does not explain)
     and the ratio; the A/A reference ratio from seed reads alone (seed reads 4-6 standing in for "best")
  6  anatomy (held-out bins) with and without the two drift-flagged tasks (BFCL, ToolHop)

    uv run --no-project python docs/round-r-data/zero_cost_checks.py > docs/round-r-data/zero_cost_checks.log
"""

from __future__ import annotations

import itertools
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

import s1_split_half as sh  # noqa: E402

from glitchmap.anatomy import reread_share  # noqa: E402
from glitchmap.power import certification_power  # noqa: E402
from glitchmap.referee import Rollout, referee  # noqa: E402
from glitchmap.signatures import record_view, score_of, split_half  # noqa: E402

TASKS = ["hotpot", "hover", "ifbench", "toolhop", "bfcl"]
N_BOOT = 1000


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def arms() -> dict[tuple[str, str], tuple[list[bool], list[list]]]:
    """(task, arm) -> (passed, [read1 codes, read2 codes] per trace). Arms: A0 GLM/GLM, A1 GLM tax + Luna judge,
    A2 Luna/Luna (R1), S Sonnet/Sonnet (R6+R6b, IFBench), B / C score-aware GLM judge on AdaMAST / MAST (R2)."""
    out = {}
    for ds in TASKS:
        src = REPO / "docs" / "round-n-data" / ("n1" if ds in ("hotpot", "hover", "ifbench") else "n3") / f"{ds}.jsonl"
        rows = _jl(src)
        out[(ds, "A0")] = ([float(o["score"]) >= 1.0 for o in rows], [o.get("reads", o.get("codes")) for o in rows])
        r1 = _jl(HERE / "r1" / ds / "judgments.jsonl")
        for a in ("a1", "a2"):
            out[(ds, a.upper())] = ([o["passed"] for o in r1], [o[a] for o in r1])
    r6 = _jl(HERE / "r6b" / "judgments.jsonl")
    out[("ifbench", "S")] = ([o["passed"] for o in r6], [o["a2"] for o in r6])
    for ds in ("hotpot", "hover", "ifbench"):
        r2 = _jl(HERE / "r2" / ds / "judgments.jsonl")
        out[(ds, "B")] = ([o["passed"] for o in r2], [o["b_adamast_scored"] for o in r2])
        out[(ds, "C")] = ([o["passed"] for o in r2], [o["c_mast_scored"] for o in r2])
    return out


def rollouts(passed, reads, keep=None):
    return [Rollout(100 + i, p, r[0], r[1]) for i, (p, r) in enumerate(zip(passed, reads, strict=True))
            if r is not None and None not in r and (keep is None or keep[i])]  # fmt: skip


def code_points() -> list[dict]:
    """Per (task, arm, code): fire rate on failures and on passes (read 1), and the referee's verdict (default rule)."""
    pts = []
    for (ds, arm), (p, r) in arms().items():
        rep = referee(rollouts(p, r), n_boot=N_BOOT, seed=0)
        for k, v in rep.codes.items():
            pts.append({"task": ds, "arm": arm, "code": k, "fail_rate": v.fires_fail / rep.n_fail,
                        "pass_rate": v.fires_pass / rep.n_pass, "fires": v.fires_fail + v.fires_pass,
                        "certified": v.certified})  # fmt: skip
    return pts


def sensitivity():
    print("== 1. threshold sensitivity: certified codes per task (pass-fire cap / kappa lower bound)")
    grid = [(0.05, 0.6), (0.10, 0.6), (0.15, 0.6), (0.05, 0.4), (0.10, 0.4), (0.15, 0.4)]
    print(f"{'task':8s} {'arm':3s} {'fail/pass':>9s}  " + "  ".join(f"{pf:.2f}/{k:.1f}" for pf, k in grid))
    totals = {}
    for (ds, arm), (p, r) in arms().items():
        rs = rollouts(p, r)
        cells = []
        for pf, k in grid:
            rep = referee(rs, max_pass_fire=pf, min_kappa=k, n_boot=N_BOOT, seed=0)
            cells.append(rep.certified)
            totals.setdefault(arm, [0] * len(grid))[grid.index((pf, k))] += len(rep.certified)
        nf = sum(not x.passed for x in rs)
        print(f"{ds:8s} {arm:3s} {nf:4d}/{len(rs) - nf:<4d}  " + "  ".join(f"{len(c):8d}" for c in cells))
        loose = cells[-1]
        if loose:
            print(f"{'':22s} certified at 0.15/0.4: {', '.join(c[:28] for c in loose)}")
    print("totals per arm  " + " | ".join(f"{a}: {t}" for a, t in totals.items()))


def power():
    print("\n== 2. power: share of 200 simulated taxonomies in which a real code is certified (null code in brackets)")
    sizes = {}
    for (ds, arm), (p, r) in arms().items():
        if arm == "A2":
            rs = rollouts(p, r)
            sizes[ds] = (sum(not x.passed for x in rs), sum(x.passed for x in rs))
    for ds, (nf, npass) in sizes.items():
        out = []
        for kap in (0.87, 0.74):
            c = certification_power(nf, npass, kappa=kap, n_sims=200, n_boot=200)
            out.append(f"kappa {kap}: {c['p_certify_real']:.2f} ({c['p_certify_null']:.2f})")
        print(f"  {ds:8s} {nf}/{npass}  " + "  ".join(out))


def positive_control():
    print("\n== 3. G5 / G5r signatures re-certified off their selection half (half A of their own split)")
    for ds in ("hotpot", "hover", "ifbench"):
        rows = _jl(REPO / "results" / "xm-20261130" / "tax" / ds / "glitchmap-traces.jsonl")
        rows = [t for t in rows if score_of(t) is not None]
        _ = [record_view(t) for t in rows]
        keys, fail = [str(t.get("input_key")) for t in rows], [score_of(t) < 1.0 for t in rows]
        r2 = _jl(HERE / "r2" / ds / "judgments.jsonl")
        assert len(r2) == len(rows) and [not o["passed"] for o in r2] == fail, f"{ds}: R2 rows are not the records"
        for node, seed in (("g5", 0), ("g5r", 1)):
            half = split_half(keys, seed=seed, strata=fail)
            codes = [[c for c in o["a_signatures"][0] if c.startswith(node + ":")] for o in r2]
            for name, h in (("A (written from)", 0), ("B (selected on)", 1)):
                rs = [Rollout(i, not f, c, c) for i, (f, c, x) in enumerate(zip(fail, codes, half, strict=True))
                      if x == h]  # fmt: skip
                rep = referee(rs, n_boot=N_BOOT, seed=0)
                print(f"  {ds:8s} {node:4s} half {name:17s} {rep.n_fail}/{rep.n_pass}: {len(rep.codes)} codes fire, "
                      f"certified {len(rep.certified)}  any-code pass-fire {rep.pass_fire_any:.1%}, "
                      f"fail-fire {rep.fail_fire_any:.1%}")  # fmt: skip


def s1_items_by_task():
    return {t: [i for i in sh.load() if i[0] == t] for t in sh.TASKS}


def maj(reads, k):
    subs = list(itertools.combinations(reads, k))
    return sum(sum(s) > k / 2 for s in subs) / len(subs)


def self_consistency():
    print("\n== 4. self-consistency from S1's reads (pass rate; calls per item at inference in brackets)")
    print(f"  {'task':10s} {'seed x1 (1)':>11s} {'maj-3 (3)':>10s} {'maj-5 (5)':>10s} {'GEPA best x1 (1)':>17s}")
    allrows = []
    for t, items in s1_items_by_task().items():
        r = [(sum(s) / 6, maj(s, 3), maj(s, 5), sum(b) / len(b)) for _, s, b in items]
        allrows += r
        m = [sum(x[j] for x in r) / len(r) for j in range(4)]
        print(f"  {t:10s} {m[0]:11.3f} {m[1]:10.3f} {m[2]:10.3f} {m[3]:17.3f}")
    m = [sum(x[j] for x in allrows) / len(allrows) for j in range(4)]
    rng = random.Random(0)
    bs = []
    for _ in range(2000):
        s = [allrows[rng.randrange(len(allrows))] for _ in allrows]
        bs.append((sum(x[2] for x in s) - sum(x[3] for x in s)) / len(s))
    bs.sort()
    print(
        f"  {'pooled':10s} {m[0]:11.3f} {m[1]:10.3f} {m[2]:10.3f} {m[3]:17.3f}   maj-5 - best "
        f"{m[2] - m[3]:+.3f} [{bs[50]:+.3f}, {bs[1949]:+.3f}]  (plug-in from 6 reads; pass/fail vote)"
    )


def rereads():
    print("\n== 5. re-read as rates: on seed-failure reads, how often the best program passes (apparent fix) and how "
          "often another seed read passes (re-read fix)")  # fmt: skip
    pooled_s, pooled_b, aa_s, aa_b = {}, {}, {}, {}
    for t, items in s1_items_by_task().items():
        seed = {(t, j): s for j, (_, s, _) in enumerate(items)}
        best = {(t, j): b for j, (_, _, b) in enumerate(items)}
        pooled_s.update(seed)
        pooled_b.update(best)
        aa_s.update({(t, j): s[:3] for j, (_, s, _) in enumerate(items)})
        aa_b.update({(t, j): s[3:] for j, (_, s, _) in enumerate(items)})
        r = reread_share(seed, best, paired=False, n_boot=500)
        print(
            f"  {t:10s} apparent {r['best_solves']:.3f}  re-read {r['reread_solves']:.3f}  difference "
            f"{r['best_solves'] - r['reread_solves']:+.3f}  ratio {r['reread_share']:.2f}"
        )
    r = reread_share(pooled_s, pooled_b, paired=False, n_boot=2000)
    keys = list(pooled_s)
    rng = random.Random(1)
    diffs = []
    for _ in range(1000):
        ks = [keys[rng.randrange(len(keys))] for _ in keys]
        q = reread_share({i: pooled_s[k] for i, k in enumerate(ks)}, {i: pooled_b[k] for i, k in enumerate(ks)},
                         paired=False, n_boot=1)  # fmt: skip
        diffs.append(q["best_solves"] - q["reread_solves"])
    diffs.sort()
    print(f"  {'pooled':10s} apparent {r['best_solves']:.3f}  re-read {r['reread_solves']:.3f}  difference "
          f"{r['best_solves'] - r['reread_solves']:+.3f} [{diffs[25]:+.3f}, {diffs[974]:+.3f}]  ratio "
          f"{r['reread_share']:.3f} {[round(x, 3) for x in r['reread_share_ci']]}")  # fmt: skip
    a = reread_share(aa_s, aa_b, paired=False, n_boot=500)
    print(
        f"  A/A reference (seed reads 1-3 as seed, 4-6 as 'best'): ratio {a['reread_share']:.3f} "
        f"{[round(x, 3) for x in a['reread_share_ci']]}; a program no better than the seed sits at 1.0"
    )


def drift():
    print("\n== 6. anatomy (held-out bins, K = 5) with and without the drift-flagged tasks")
    items = sh.load()
    for label, sub in (("all 8 tasks", items), ("without BFCL, ToolHop", [i for i in items if i[0] not in
                       ("bfcl", "toolhop")])):  # fmt: skip
        c = sh.contrib(sub)
        lo, hi = sh.boot(sub, sh.share)
        print(f"  {label:22s} rows {len(sub)}  net {100 * sum(c.values()):+.2f} pp  never {100 * c['never']:+.2f}  "
              f"flaky {100 * c['flaky']:+.2f}  always {100 * c['always']:+.2f}  flaky share {sh.share(sub):.2f} "
              f"[{lo:.2f}, {hi:.2f}]")  # fmt: skip


def main():
    sensitivity()
    power()
    positive_control()
    self_consistency()
    rereads()
    drift()


if __name__ == "__main__":
    main()
