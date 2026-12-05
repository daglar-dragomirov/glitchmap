"""Y1: N1 re-derived from docs/round-n-data/n1 and stress-tested. No model call.

A  reproduce the node's numbers (eps2 of fate on the history tier and on AdaMAST's first code, AUCs, false-fire)
B  unit mismatch: the judged trace is ONE base read; the fate unit is (row, run) where THAT run's seed failed.
   How often did the judged trace pass on a fate row? Does the result survive on rows whose judged trace failed?
C  what is left without the dead tier (rows nobody ever solves)
D  AdaMAST's best shot: any-code, full code set, union of both reads, n-codes in either direction, the best single
   code picked in-sample (optimistic upper bound), leave-one-row-out target encoding of the first code
E  predictors that need NO history: the judged trace's own score (one more read of the base program), and the pass
   rate of the seed program in the OTHER five fate runs (five re-reads of the same program, no optimizer history)
F  the null outcome: instead of "this run's best program solves it", "another run's seed read solves it"
   (re-read only). Tier-wise: best-solves minus re-read-solves = the optimizer's share at whole-run level
G  threshold sensitivity of the tier
H  judge test-retest (any code)
"""
import json
import math
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments" / "screens"))
import fatejudge as fj  # noqa: E402

from glitchmap.stats import auc, cohen_kappa_binary as kappa, epsilon_squared as eps2  # noqa: E402

NB = 2000


def q(xs, p):
    v = sorted(x for x in xs if not math.isnan(x))
    return v[min(len(v) - 1, max(0, int(p * len(v))))] if v else float("nan")


def ci(xs):
    return f"[{q(xs, 0.025):+.3f}, {q(xs, 0.975):+.3f}]"


fates_all = json.loads((REPO / "experiments/screens/data/gepa_fates.json").read_text(encoding="utf-8"))["fates"]
pool_ff = [0, 0]
for ds in ("hotpot", "hover", "ifbench"):
    rows = [json.loads(x) for x in (REPO / f"docs/round-n-data/n1/{ds}.jsonl").read_text(encoding="utf-8").splitlines()]
    node = json.loads((REPO / f"docs/round-n-data/n1/{ds}.result.json").read_text(encoding="utf-8"))
    ok = [r for r in rows if all(x is not None for x in r["reads"])]
    rates = fj.row_rates(ds)
    runs = fates_all[ds]
    by = {r["id"]: r for r in ok}
    first = {i: (r["reads"][0][0] if r["reads"][0] else "none") for i, r in by.items()}
    klass = {i: fj.cls(rates.get(i)) for i in by}
    units = {}  # row -> list of (run index, outcome: best solves)
    for i in by:
        v = str(i)
        for k, run in enumerate(runs):
            sd = run["seed"].get(v)
            if sd is not None and sd < 1.0:
                units.setdefault(i, []).append((k, 1.0 if run["best"].get(v, 0.0) >= 1.0 else 0.0))
    ids = sorted(units)
    rng = random.Random(0)
    boots = [[ids[rng.randrange(len(ids))] for _ in ids] for _ in range(NB)]

    def flat(sample, f, sub=None):
        g, ys = [], []
        for i in sample:
            if sub is not None and i not in sub:
                continue
            for k, y in units[i]:
                g.append(f(i, k))
                ys.append(y)
        return g, ys

    def E(sample, f, sub=None):
        return eps2(*flat(sample, f, sub))

    def A(sample, f, sub=None):
        g, ys = flat(sample, f, sub)
        return auc(g, [int(y) for y in ys])

    def both(name, stat, f, sub=None, ref=None):
        v = stat(ids, f, sub)
        bs = [stat(s, f, sub) for s in boots]
        s = f"   {name:<58} {v:+.3f} {ci(bs)}"
        if ref is not None:
            d = [stat(s_, ref, sub) - stat(s_, f, sub) for s_ in boots]
            s += f"   history minus this {stat(ids, ref, sub) - v:+.3f} {ci(d)}"
        print(s)
        return v

    def t_cls(i, k):
        return klass[i]

    def t_rate(i, k):
        return rates.get(i, 0.0)

    def t_first(i, k):
        return first[i]

    npairs = sum(len(v) for v in units.values())
    tiers = {c: sum(klass[i] == c for i in ids) for c in ("dead", "hard", "easy", "unknown")}
    print(f"\n================ {ds}: judged rows {len(ok)}, fate rows {len(ids)}, pairs {npairs}, best solves "
          f"{sum(y for v in units.values() for _, y in v) / npairs:.3f}; tiers {tiers}")
    print("A  reproduce (node values in brackets)")
    e_c = E(ids, t_cls)
    e_a = E(ids, t_first)
    d = [E(s, t_cls) - E(s, t_first) for s in boots]
    print(f"   eps2 tier {e_c:.4f} ({node['eps2_class']})  eps2 AdaMAST first code {e_a:.4f} ({node['eps2_adamast']})  "
          f"diff {e_c - e_a:+.4f} {ci(d)} ({node['diff_ci']})")
    print(f"   AUC history rate {A(ids, t_rate):.4f} ({node['auc_class_rate']})  AUC -n_codes "
          f"{A(ids, lambda i, k: -len(set(by[i]['reads'][0]))):.4f} ({node['auc_adamast_ncodes']})")
    passes = [r for r in ok if r["score"] >= 1.0]
    fails = [r for r in ok if r["score"] < 1.0]
    ff = sum(1 for r in passes if r["reads"][0])
    pool_ff[0] += ff
    pool_ff[1] += len(passes)
    fjn = sum(1 for r in fails if r["reads"][0])
    print(f"   passes {len(passes)} fails {len(fails)}; any code on passes {ff}/{len(passes)} = {ff / len(passes):.3f}, "
          f"on fails {fjn}/{len(fails)} = {fjn / len(fails):.3f}")
    fire = [int(bool(r["reads"][0])) for r in ok]
    fl = [int(r["score"] < 1.0) for r in ok]
    print(f"   AdaMAST as a blind failure detector on the judged traces: AUC any-code {auc(fire, fl):.3f}, AUC n-codes "
          f"{auc([len(set(r['reads'][0])) for r in ok], fl):.3f}")

    print("B  unit mismatch: judged trace (one base read) vs the failing read of the fate run")
    jp = [i for i in ids if by[i]["score"] >= 1.0]
    jf = {i for i in ids if by[i]["score"] < 1.0}
    print(f"   fate rows whose judged trace PASSED: {len(jp)}/{len(ids)} = {len(jp) / len(ids):.3f}; pairs on them "
          f"{sum(len(units[i]) for i in jp)}/{npairs}")
    print("   by tier (rows with judged trace passed / all): " + ", ".join(
        f"{c} {sum(1 for i in jp if klass[i] == c)}/{sum(1 for i in ids if klass[i] == c)}"
        for c in ("dead", "hard", "easy")))
    print(f"   restricted to rows whose judged trace FAILED ({len(jf)} rows, {sum(len(units[i]) for i in jf)} pairs):")
    both("eps2 tier", E, t_cls, jf)
    both("eps2 AdaMAST first code", E, t_first, jf, ref=t_cls)
    both("AUC history rate", A, t_rate, jf)

    print("C  without the dead tier")
    nd = {i for i in ids if klass[i] != "dead"}
    npd = sum(len(units[i]) for i in nd)
    print(f"   non-dead rows {len(nd)}, pairs {npd}, best solves "
          f"{sum(y for i in nd for _, y in units[i]) / max(1, npd):.3f}")
    both("eps2 tier (hard vs easy)", E, t_cls, nd)
    both("AUC history rate", A, t_rate, nd)
    both("eps2 AdaMAST first code", E, t_first, nd, ref=t_cls)
    for c in ("dead", "hard", "easy"):
        ys = [y for i in ids if klass[i] == c for _, y in units[i]]
        if ys:
            print(f"   {c:<5} rows {sum(1 for i in ids if klass[i] == c):>3} pairs {len(ys):>4}  best solves "
                  f"{sum(ys) / len(ys):.3f}")

    print("D  AdaMAST's best shot on the fate outcome (history minus the AdaMAST variant in the last column)")
    both("eps2 any code (read 1)", E, lambda i, k: bool(by[i]["reads"][0]), ref=t_cls)
    both("eps2 full code set (read 1)", E, lambda i, k: frozenset(by[i]["reads"][0]), ref=t_cls)
    both("eps2 code set, union of both reads", E,
         lambda i, k: frozenset(by[i]["reads"][0]) | frozenset(by[i]["reads"][1]), ref=t_cls)
    a_n = A(ids, lambda i, k: len(set(by[i]["reads"][0])))
    print(f"   AUC n-codes, better direction                               {max(a_n, 1 - a_n):.3f}")
    codes = sorted({c for r in ok for c in r["reads"][0]})
    best = max(((abs(A(ids, lambda i, k, c=c: int(c in by[i]["reads"][0])) - 0.5), c) for c in codes),
               default=(0, None))
    print(f"   best single code picked in-sample (optimistic): {best[1]} AUC distance from 0.5 = {best[0]:.3f}")
    tot = {}
    cnt = {}
    for i in ids:
        for _, y in units[i]:
            tot[first[i]] = tot.get(first[i], 0) + y
            cnt[first[i]] = cnt.get(first[i], 0) + 1
    allm = sum(tot.values()) / sum(cnt.values())

    def loo(i, k):
        c = first[i]
        s = tot[c] - sum(y for _, y in units[i])
        n = cnt[c] - len(units[i])
        return s / n if n else allm

    print(f"   AUC first code, leave-one-row-out target encoding            {A(ids, loo):.3f}")

    print("E  predictors with no optimizer history")
    both("eps2 judged trace passed (1 extra base read)", E, lambda i, k: by[i]["score"] >= 1.0, ref=t_cls)
    both("AUC judged-trace score (1 extra base read)", A, lambda i, k: by[i]["score"], ref=t_rate)

    def seed_other(i, k):
        v = [1.0 if runs[j]["seed"][str(i)] >= 1.0 else 0.0 for j in range(len(runs)) if j != k]
        return sum(v) / len(v)

    both("AUC seed pass rate in the other 5 fate runs (5 re-reads)", A, seed_other, ref=t_rate)
    both("eps2 tiers of that 5-re-read rate (0 / <=.5 / >.5)", E, lambda i, k: fj.cls(seed_other(i, k)), ref=t_cls)

    def best_other(i, k):
        v = [1.0 if runs[j]["best"][str(i)] >= 1.0 else 0.0 for j in range(len(runs)) if j != k]
        return sum(v) / len(v)

    both("AUC best-program pass rate in the other 5 fate runs", A, best_other, ref=t_rate)
    dis = []
    for a in range(len(runs)):
        for b in range(a + 1, len(runs)):
            ks = [k for k in runs[a]["seed"] if k in runs[b]["seed"]]
            dis.append(sum((runs[a]["seed"][k] >= 1) != (runs[b]["seed"][k] >= 1) for k in ks) / len(ks))
    print(f"   seed reads of two fate runs disagree on {min(dis):.3f}..{max(dis):.3f} of rows (0 = cached copies)")

    print("F  null outcome: another run's SEED read solves the row (re-read only) vs this run's BEST program solves it")

    def nullflat(sample, f):
        g, ys = [], []
        for i in sample:
            for k, _ in units[i]:
                for j in range(len(runs)):
                    if j != k:
                        g.append(f(i, k))
                        ys.append(1.0 if runs[j]["seed"][str(i)] >= 1.0 else 0.0)
        return g, ys

    g, ys = nullflat(ids, t_rate)
    an = auc(g, [int(y) for y in ys])
    bs = []
    for s in boots[:500]:
        g_, y_ = nullflat(s, t_rate)
        bs.append(auc(g_, [int(y) for y in y_]))
    g, ys2 = nullflat(ids, t_cls)
    print(f"   AUC history rate for the null outcome {an:.3f} {ci(bs)}; eps2 tier for the null outcome "
          f"{eps2(g, ys2):.3f}; null outcome rate {sum(ys) / len(ys):.3f}")

    def upl(sample, c):
        b = [y for i in sample if klass[i] == c for _, y in units[i]]
        n = [1.0 if runs[j]["seed"][str(i)] >= 1.0 else 0.0 for i in sample if klass[i] == c for k, _ in units[i]
             for j in range(len(runs)) if j != k]
        return (sum(b) / len(b) if b else float("nan")), (sum(n) / len(n) if n else float("nan"))

    for c in ("dead", "hard", "easy"):
        b, n = upl(ids, c)
        ds_ = []
        for s in boots[:1000]:
            t = upl(s, c)
            ds_.append(t[0] - t[1])
        print(f"   {c:<5} best solves {b:.3f}  a re-read of the seed solves {n:.3f}  optimizer's share {b - n:+.3f} "
              f"{ci(ds_)}")
    tot_gain = 0.0
    gain = {}
    nrow = {}
    for i in by:
        gi = sum((run["best"][str(i)] >= 1.0) - (run["seed"][str(i)] >= 1.0) for run in runs) / len(runs)
        gain[klass[i]] = gain.get(klass[i], 0.0) + gi
        nrow[klass[i]] = nrow.get(klass[i], 0) + 1
        tot_gain += gi
    print("   net gain best - seed over the judged rows (regressions included), by tier: " + ", ".join(
        f"{c}: {nrow.get(c, 0)} rows ({nrow.get(c, 0) / len(by):.0%}), {gain.get(c, 0) / tot_gain:.0%} of the gain"
        for c in ("dead", "hard", "easy")))

    print("G  tier threshold sensitivity (eps2 of the fate outcome)")
    for dthr in (0.0, 0.02, 0.05, 0.10):
        cells = []
        for h in (0.3, 0.5, 0.7):
            def part(i, k, dthr=dthr, h=h):
                r = rates.get(i, 0)
                return "d" if r <= dthr else ("h" if r <= h else "e")
            cells.append(f"hard<={h:.1f}: {E(ids, part):.3f}")
        print(f"   dead<={dthr:.2f}: " + "  ".join(cells))
    print("H  judge test-retest")
    f1 = [int(bool(r["reads"][0])) for r in ok]
    f2 = [int(bool(r["reads"][1])) for r in ok]
    coded = [r for r in ok if r["reads"][0] or r["reads"][1]]
    same_first = sum((r["reads"][0][:1] == r["reads"][1][:1]) for r in coded)
    print(f"   any-code kappa {kappa(f1, f2):.3f}; among traces coded in either read, the first code is the same in "
          f"{same_first}/{len(coded)} = {same_first / max(1, len(coded)):.3f}")
print(f"\npooled false-fire on passing rollouts, read 1: {pool_ff[0]}/{pool_ff[1]} = {pool_ff[0] / pool_ff[1]:.4f}")
