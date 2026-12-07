"""Y4: rule-power and A/A checks for the nodes proposed in GLITCHMAP-NEXT-FABLE-20261205.md. No model call.

(The power of certification (i)-(iii) is in y5_mode_ceiling.py, part B.)

B  is criterion (iv) passable at all? Incremental eps2 over the history tier of an ORACLE code ("the judged trace
   failed") and of the same oracle with 10 % / 20 % label noise, on N1's real fate units. If even the oracle cannot
   pass (iv), the criterion has no power and must not be a gate.
C  the pooled false-fire clause: sampling error at N1 / N3 sizes
D  N2's third clause, d(hard) >= 2 x d(dead), at the reported effects (normal approximation from the reported CIs)
E  tool-using tasks: how many non-dead (task, row) clusters a replication needs for the fate AUC without the dead
   tier to have a lower bound above 0.5 (resampling N3's 26 non-dead clusters with replacement to size n)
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

from glitchmap.stats import epsilon_squared as eps2  # noqa: E402


def q(xs, p):
    v = sorted(x for x in xs if not math.isnan(x))
    return v[min(len(v) - 1, max(0, int(p * len(v))))]


print("=== B. criterion (iv): incremental eps2 over the history tier of an oracle code on N1's fate units")
fates_all = json.loads((REPO / "experiments/screens/data/gepa_fates.json").read_text(encoding="utf-8"))["fates"]
for ds in ("hotpot", "hover", "ifbench"):
    rows = [json.loads(x) for x in (REPO / f"docs/round-n-data/n1/{ds}.jsonl").read_text(encoding="utf-8").splitlines()]
    ok = {r["id"]: r for r in rows if all(x is not None for x in r["reads"])}
    rates = fj.row_rates(ds)
    klass = {i: fj.cls(rates.get(i)) for i in ok}
    units = {}
    for i in ok:
        for run in fates_all[ds]:
            sd = run["seed"].get(str(i))
            if sd is not None and sd < 1.0:
                units.setdefault(i, []).append(1.0 if run["best"].get(str(i), 0.0) >= 1.0 else 0.0)
    ids = sorted(units)
    r_ = random.Random(0)
    boots = [[ids[r_.randrange(len(ids))] for _ in ids] for _ in range(1000)]
    for noise in (0.0, 0.1, 0.2):
        r2 = random.Random(1)
        code = {i: int((ok[i]["score"] < 1.0) != (r2.random() < noise)) for i in ids}

        def inc(sample, code=code):
            g0, g1, ys = [], [], []
            for i in sample:
                for y in units[i]:
                    g0.append(klass[i])
                    g1.append((klass[i], code[i]))
                    ys.append(y)
            return eps2(g1, ys) - eps2(g0, ys)

        bs = [inc(s) for s in boots]
        print(f"   {ds:<8} oracle 'judged trace failed' with {noise:.0%} label noise: incremental eps2 {inc(ids):+.4f} "
              f"[{q(bs, .025):+.4f}, {q(bs, .975):+.4f}]  -> (iv) {'PASSES' if q(bs, .025) > 0 else 'fails'}")

print("\n=== C. pooled false-fire clause (>= 15 %): standard error of a pooled rate")
for name, n in (("N1 sizes, 360 passing traces", 360), ("N3 sizes, 197 passing rollouts on 99 rows (~3 per row)", 197)):
    for p in (0.10, 0.15, 0.20, 0.46):
        se = math.sqrt(p * (1 - p) / n)
        print(f"   {name}: true rate {p:.2f} -> se {100 * se:.1f} pp (x1.5 if rollouts of one row agree), "
              f"P(observed >= 15 %) = {0.5 * (1 - math.erf((0.15 - p) / (se * math.sqrt(2)))):.2f}")

print("\n=== D. N2's third clause at the reported effects (normal approximation; CIs from docs/SCREENS.md)")


def phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


for name, dh, lo_h, hi_h, dd, lo_d, hi_d in (("HotpotQA", 15.6, 9.9, 21.5, 7.9, 5.5, 10.3),
                                             ("HoVer", 13.4, 9.0, 18.2, 0.9, -0.6, 2.5)):
    se_h, se_d = (hi_h - lo_h) / 3.92, (hi_d - lo_d) / 3.92
    m, se = dh - 2 * dd, math.sqrt(se_h ** 2 + 4 * se_d ** 2)
    print(f"   {name}: d(hard) {dh} (se {se_h:.2f}), d(dead) {dd} (se {se_d:.2f}); d(hard) - 2 d(dead) = {m:+.2f} "
          f"(se {se:.2f}); if the true values equal the observed ones, P(clause passes on a re-run) = {phi(m / se):.2f}; "
          f"P(d(hard) >= 5 and lb > 0) ~ {phi((dh - max(5, 1.96 * se_h)) / se_h):.2f}")

print("\n=== E. tool-using tasks: non-dead clusters needed (resampling N3's non-dead clusters to size n, 2,000 draws)")
clusters = {}
for ds in ("toolhop", "bfcl"):
    res = json.loads((REPO / f"docs/round-n-data/n3/{ds}.result.json").read_text(encoding="utf-8"))
    for row, rate, _negn, y in res["pairs"]:
        clusters.setdefault((ds, row), []).append((rate, y))
nd = [k for k in sorted(clusters) if all(p[0] > 0.05 for p in clusters[k])]


def auc_pairs(ps):
    pos = [s for s, t in ps if t]
    neg = [s for s, t in ps if not t]
    if not pos or not neg:
        return float("nan")
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


base = auc_pairs([p for k in nd for p in clusters[k]])
print(f"   observed: {len(nd)} non-dead clusters, AUC {base:.3f}")
r_ = random.Random(0)
for n in (26, 50, 75, 100, 150):
    vals = [auc_pairs([p for k in (nd[r_.randrange(len(nd))] for _ in range(n)) for p in clusters[k]])
            for _ in range(2000)]
    lo, hi = q(vals, 0.025), q(vals, 0.975)
    print(f"   n = {n:>3} clusters: 95 % of resampled AUCs in [{lo:.3f}, {hi:.3f}]  (half-width {(hi - lo) / 2:.3f}); "
          f"a true AUC of {base:.2f} has its lower bound above 0.5: {'yes' if base - (hi - lo) / 2 > 0.5 else 'no'}")
