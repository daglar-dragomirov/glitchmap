"""Y5: how much room is left for a MODE layer (named codes) on top of the history tier? And can a real code pass the
referee's certification at N1's sample size? No model call.

A  ceiling of ANY row-level predictor of fate: eps2 of the outcome on the row's identity (every row its own group;
   eps2 is corrected for the number of groups). Whatever a code computed from the row or from one of its traces can
   explain is bounded by it. Compared with the 3-level tier, the rate in 6 bins, and tier x (judged trace failed).
   On N1's fate units (six xm runs) and on the RIDER store (x7's runs; tier from the other runs).
B  certification (i)-(iii), cleaner parametrization than y4-A: the code fires with probability `sens` on failing and
   `pf` on passing traces in BOTH reads; the second read copies the first with probability `rho`, else it is an
   independent draw (so the marginals stay exact and rho sets the test-retest agreement).
"""
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments" / "screens"))
sys.path.insert(0, str(REPO / "docs" / "fable-20261204" / "replays"))
import fatejudge as fj  # noqa: E402
from fmlib import server_states  # noqa: E402

from glitchmap.stats import epsilon_squared as eps2  # noqa: E402


def q(xs, p):
    v = sorted(x for x in xs if not math.isnan(x))
    return v[min(len(v) - 1, max(0, int(p * len(v))))]


def bins6(r):
    return 0 if r <= 0 else 1 if r <= 0.05 else 2 if r <= 0.25 else 3 if r <= 0.5 else 4 if r <= 0.75 else 5


def report(name, units, tier, rate, extra=None, nb=1000):
    """units: row -> list of outcomes."""
    ids = [i for i in sorted(units) if len(units[i]) >= 1]
    multi = [i for i in ids if len(units[i]) >= 2]
    r_ = random.Random(0)
    boots = [[ids[r_.randrange(len(ids))] for _ in ids] for _ in range(nb)]

    def stat(sample):
        g_row, g_t, g_b, g_x, ys = [], [], [], [], []
        for pos, i in enumerate(sample):
            for y in units[i]:
                g_row.append(pos)  # a resampled row is its own group
                g_t.append(tier[i])
                g_b.append(bins6(rate[i]))
                g_x.append((tier[i], extra[i]) if extra else 0)
                ys.append(y)
        e_row, e_t, e_b = eps2(g_row, ys), eps2(g_t, ys), eps2(g_b, ys)
        return e_row, e_t, e_b, (eps2(g_x, ys) if extra else float("nan"))

    e = stat(ids)
    bs = [stat(s) for s in boots]
    d = [b[0] - b[1] for b in bs]
    n = sum(len(units[i]) for i in ids)
    s = (f"{name:<22} rows {len(ids):>4} (>= 2 units: {len(multi):>4}) pairs {n:>5}  eps2 row identity {e[0]:.3f}  "
         f"tier {e[1]:.3f}  rate in 6 bins {e[2]:.3f}  room above the tier {e[0] - e[1]:+.3f} "
         f"[{q(d, .025):+.3f}, {q(d, .975):+.3f}]")
    if extra:
        s += f"  tier x judged-trace-failed {e[3]:.3f}"
    print(s)


print("=== A. ceiling of any row-level code on the fate outcome")
fates_all = json.loads((REPO / "experiments/screens/data/gepa_fates.json").read_text(encoding="utf-8"))["fates"]
for ds in ("hotpot", "hover", "ifbench"):
    rows = [json.loads(x) for x in (REPO / f"docs/round-n-data/n1/{ds}.jsonl").read_text(encoding="utf-8").splitlines()]
    ok = {r["id"]: r for r in rows if all(x is not None for x in r["reads"])}
    rates = fj.row_rates(ds)
    units = {}
    for i in ok:
        for run in fates_all[ds]:
            sd = run["seed"].get(str(i))
            if sd is not None and sd < 1.0:
                units.setdefault(i, []).append(1.0 if run["best"].get(str(i), 0.0) >= 1.0 else 0.0)
    report(f"N1 {ds}", units, {i: fj.cls(rates.get(i)) for i in ok}, {i: rates.get(i, 0.0) for i in ok},
           extra={i: int(ok[i]["score"] < 1.0) for i in ok})

meta = json.loads((REPO / "docs/fable-20261204/data/run_meta.json").read_text())
groups = defaultdict(list)
for r in server_states():
    m = meta.get(r["name"], {})
    w = m.get("w", "glm-5.3-flash" if r["name"].startswith("loop/") else "?")
    if "glm" not in (w or "") or np.isnan(r["S"]).any() or len(r["S"]) < 4:
        continue
    if "agent" in r["name"] or "rider" in r["name"]:
        continue
    groups[(r["bench"], r["S"].shape[1])].append(r)
for (bench, n), rs in sorted(groups.items()):
    if len(rs) < 3 or bench in ("fnxl", "tau2"):
        continue
    units = {}
    allrate = np.concatenate([(x["S"] >= 1).astype(float) for x in rs], 0).mean(0)
    for k, r in enumerate(rs):
        S = (r["S"] >= 1).astype(float)
        best = int(np.argmax(r["S"].mean(1)))
        for i in np.where(S[0] < 1)[0]:
            units.setdefault(int(i), []).append(float(S[best, i] >= 1))
    # tier from ALL runs here (favours the tier slightly; the ceiling is in-sample too)
    report(f"store {bench} ({len(rs)} runs)", units, {i: fj.cls(float(allrate[i])) for i in units},
           {i: float(allrate[i]) for i in units}, nb=300)

print("\n=== B. certification (i)-(iii) of one synthetic code, 300 simulations x 400 bootstrap resamples")
rng = np.random.default_rng(0)


def kappa_rows(a, b):
    po = (a == b).mean(1)
    pa, pb = a.mean(1), b.mean(1)
    pe = pa * pb + (1 - pa) * (1 - pb)
    return np.where(pe >= 1, 1.0, (po - pe) / np.where(pe >= 1, 1, 1 - pe))


def certify(fail, sens, pf, rho, sims=300, nb=400):
    n = len(fail)
    p = np.where(fail == 1, sens, pf)
    out = np.zeros(4)
    kap = []
    for _ in range(sims):
        r1 = rng.random(n) < p
        r2 = np.where(rng.random(n) < rho, r1, rng.random(n) < p)
        idx = rng.integers(0, n, size=(nb, n))
        f, a, b = fail[idx], r1[idx].astype(float), r2[idx].astype(float)
        lift = (a * f).sum(1) / np.maximum(1, f.sum(1)) - (a * (1 - f)).sum(1) / np.maximum(1, (1 - f).sum(1))
        ks = kappa_rows(a, b)
        c1 = np.quantile(lift, 0.025) > 0
        c2 = r1[fail == 0].mean() <= 0.05
        c3 = np.quantile(ks, 0.025) >= 0.6
        kap.append(float(kappa_rows(r1[None].astype(float), r2[None].astype(float))[0]))
        out += [c1, c2, c3, c1 and c2 and c3]
    return out / sims, float(np.mean(kap))


for label, nf, npass in (("100 fails / 100 passes (N1 HotpotQA, HoVer)", 100, 100),
                         ("44 fails / 154 passes (N1 IFBench)", 44, 154),
                         ("300 fails / 300 passes (a 600-trace set)", 300, 300)):
    fail = np.array([1] * nf + [0] * npass)
    print(f"-- {label}")
    for name, s, f in (("null, rare", 0.03, 0.03), ("null, common", 0.30, 0.30), ("AdaMAST-like", 0.35, 0.25),
                       ("real, weak", 0.15, 0.02), ("real, moderate", 0.30, 0.02), ("real, strong", 0.50, 0.02),
                       ("real, strong, pf 4 %", 0.50, 0.04)):
        cells = []
        for rho in (0.7, 0.85, 0.95):
            p, k = certify(fail, s, f, rho)
            cells.append(f"rho {rho:.2f} (kappa {k:.2f}): lift {p[0]:.2f} pf {p[1]:.2f} kappa {p[2]:.2f} ALL {p[3]:.2f}")
        print(f"   {name:<22} sens {s:.2f} pass-fire {f:.2f} | " + " | ".join(cells))
