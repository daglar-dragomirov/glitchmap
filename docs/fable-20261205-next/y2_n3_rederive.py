"""Y2: N3 re-derived from docs/round-n-data/n3 and stress-tested. No model call.

A  reproduce per-task and pooled AUC (history rate vs AdaMAST n-codes), bootstrap over (task, row)
B  how many distinct rows carry the result; how much of it is the dead tier (rate <= 0.05)
C  pooling: within-task concordance only (a pooled AUC can be inflated by a between-task difference)
D  predictors with no optimizer history: the base program's pass rate over the three fresh reads of this node
E  AdaMAST's best shot: n-codes in either direction, share of reads with any code, best single code in-sample
F  AdaMAST as a blind failure detector on the judged rollouts; per-code pass / fail fire for frequent codes
"""
import json
import math
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NB = 2000


def auc(score, y):
    pos = [s for s, t in zip(score, y) if t]
    neg = [s for s, t in zip(score, y) if not t]
    if not pos or not neg:
        return float("nan")
    return sum((p > q_) + 0.5 * (p == q_) for p in pos for q_ in neg) / (len(pos) * len(neg))


def q(xs, p):
    v = sorted(x for x in xs if not math.isnan(x))
    return v[min(len(v) - 1, max(0, int(p * len(v))))] if v else float("nan")


def ci(xs):
    return f"[{q(xs, 0.025):+.3f}, {q(xs, 0.975):+.3f}]"


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


clusters = {}  # (task, row) -> list of dict(rate, ncodes, y, base, anyshare, codes)
for ds in ("toolhop", "bfcl"):
    recs = [json.loads(x) for x in (REPO / f"docs/round-n-data/n3/{ds}.jsonl").read_text(encoding="utf-8").splitlines()]
    res = json.loads((REPO / f"docs/round-n-data/n3/{ds}.result.json").read_text(encoding="utf-8"))
    ok = [r for r in recs if all(x is not None for x in r["codes"])]
    by = {}
    for r in ok:
        by.setdefault(r["row"], []).append(r)
    base = {i: sum(r["score"] >= 1 for r in v) / len(v) for i, v in by.items()}
    anysh = {i: sum(bool(r["codes"][0]) for r in v) / len(v) for i, v in by.items()}
    codes = sorted({c for r in ok for c in r["codes"][0]})
    csh = {i: {c: sum(c in r["codes"][0] for r in v) / len(v) for c in codes} for i, v in by.items()}
    pairs = res["pairs"]
    for row, rate, negn, y in pairs:
        clusters.setdefault((ds, row), []).append(
            {"rate": rate, "ncodes": -negn, "y": y, "base": base[row], "any": anysh[row], "codes": csh[row]})
    rows = sorted({p[0] for p in pairs})
    y = [p[3] for p in pairs]
    dead_pairs = [p for p in pairs if p[1] <= 0.05]
    print(f"\n================ {ds}: rollouts {len(recs)} (judged in both reads {len(ok)}), pass rate "
          f"{sum(r['score'] >= 1 for r in ok) / len(ok):.3f}; saved runs {res['saved_runs']}; fate pairs {len(pairs)} "
          f"on {len(rows)} distinct rows; best solves {sum(y) / len(y):.3f}")
    print(f"A  AUC history rate {auc([p[1] for p in pairs], y):.4f} ({res['auc_class_rate']}); AUC -n_codes "
          f"{auc([p[2] for p in pairs], y):.4f} ({res['auc_adamast']})")
    print(f"B  pairs with history rate <= 0.05 (dead): {len(dead_pairs)} on {len({p[0] for p in dead_pairs})} rows, "
          f"solved {sum(p[3] for p in dead_pairs)}; non-dead pairs {len(pairs) - len(dead_pairs)} on "
          f"{len({p[0] for p in pairs if p[1] > 0.05})} rows")
    nd = [p for p in pairs if p[1] > 0.05]
    print(f"   without the dead pairs: AUC history rate {auc([p[1] for p in nd], [p[3] for p in nd]):.3f}, "
          f"AUC -n_codes {auc([p[2] for p in nd], [p[3] for p in nd]):.3f} (n {len(nd)}, solved "
          f"{sum(p[3] for p in nd)})")
    print(f"D  AUC of the base pass rate over this node's 3 fresh reads (no history): "
          f"{auc([base[p[0]] for p in pairs], y):.3f}")
    a_n = auc([-p[2] for p in pairs], y)
    best = max((abs(auc([csh[p[0]][c] for p in pairs], y) - 0.5), c) for c in codes)
    print(f"E  AdaMAST n-codes, better direction {max(a_n, 1 - a_n):.3f}; share of reads with any code "
          f"{auc([anysh[p[0]] for p in pairs], y):.3f} (more codes -> more often solved if > 0.5); best single code "
          f"in-sample {best[1]}: distance from 0.5 = {best[0]:.3f}")
    passes = [r for r in ok if r["score"] >= 1]
    fails = [r for r in ok if r["score"] < 1]
    fl = [int(r["score"] < 1) for r in ok]
    print(f"F  any code on passes {sum(bool(r['codes'][0]) for r in passes)}/{len(passes)} = "
          f"{sum(bool(r['codes'][0]) for r in passes) / len(passes):.3f}, on fails "
          f"{sum(bool(r['codes'][0]) for r in fails)}/{len(fails)} = "
          f"{sum(bool(r['codes'][0]) for r in fails) / len(fails):.3f}; blind failure detector AUC n-codes "
          f"{auc([len(set(r['codes'][0])) for r in ok], fl):.3f}; any-code kappa read 1 vs 2 "
          f"{kappa([int(bool(r['codes'][0])) for r in ok], [int(bool(r['codes'][1])) for r in ok]):.3f}")
    print(f"   taxonomy: {res['taxonomy_codes']} codes, gate kappa {res['taxonomy_gate'].get('final_kappa')} on "
          f"{res['taxonomy_gate'].get('final_kappa_n_subjects')} subjects; codes ever fired in read 1: {len(codes)}")
    freq = sorted(codes, key=lambda c: -sum(c in r["codes"][0] for r in ok))[:6]
    for c in freq:
        fp = sum(c in r["codes"][0] for r in passes) / len(passes)
        ffl = sum(c in r["codes"][0] for r in fails) / len(fails)
        k = kappa([int(c in r["codes"][0]) for r in ok], [int(c in r["codes"][1]) for r in ok])
        print(f"   code {c:<5} fires on {fp:.3f} of passes, {ffl:.3f} of fails; test-retest kappa {k:.3f}")

keys = sorted(clusters)
rng = random.Random(0)
boots = [[keys[rng.randrange(len(keys))] for _ in keys] for _ in range(NB)]


def pooled(ks, f):
    ps = [p for k in ks for p in clusters[k]]
    return auc([f(p) for p in ps], [p["y"] for p in ps])


def within(ks, f):
    """Concordance over pairs of units of the SAME task only."""
    num = den = 0.0
    for t in ("toolhop", "bfcl"):
        ps = [p for k in ks if k[0] == t for p in clusters[k]]
        pos = [f(p) for p in ps if p["y"]]
        neg = [f(p) for p in ps if not p["y"]]
        num += sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)
        den += len(pos) * len(neg)
    return num / den if den else float("nan")


print(f"\n================ pooled: {sum(len(v) for v in clusters.values())} pairs, {len(keys)} (task, row) clusters")
for name, f in (("history rate", lambda p: p["rate"]), ("AdaMAST -n_codes", lambda p: -p["ncodes"]),
                ("base pass rate, 3 fresh reads", lambda p: p["base"])):
    print(f"   {name:<32} pooled AUC {pooled(keys, f):.3f} {ci([pooled(s, f) for s in boots])}   within-task "
          f"{within(keys, f):.3f} {ci([within(s, f) for s in boots])}")
for name, f, g in (("history minus AdaMAST", lambda p: p["rate"], lambda p: -p["ncodes"]),
                   ("history minus base pass rate", lambda p: p["rate"], lambda p: p["base"])):
    d = [pooled(s, f) - pooled(s, g) for s in boots]
    dw = [within(s, f) - within(s, g) for s in boots]
    print(f"   {name:<32} pooled {pooled(keys, f) - pooled(keys, g):+.3f} {ci(d)}   within-task "
          f"{within(keys, f) - within(keys, g):+.3f} {ci(dw)}")
nd = [k for k in keys if all(p["rate"] > 0.05 for p in clusters[k])]
rng2 = random.Random(1)
bnd = [[nd[rng2.randrange(len(nd))] for _ in nd] for _ in range(NB)]
print(f"   without dead clusters ({len(nd)} clusters, {sum(len(clusters[k]) for k in nd)} pairs): history "
      f"{pooled(nd, lambda p: p['rate']):.3f} {ci([pooled(s, lambda p: p['rate']) for s in bnd])}, AdaMAST "
      f"{pooled(nd, lambda p: -p['ncodes']):.3f}, base rate {pooled(nd, lambda p: p['base']):.3f} "
      f"{ci([pooled(s, lambda p: p['base']) for s in bnd])}")

# G  the judged traces come from a different serving set-up than the fate runs (fatetools.py docstring: fresh base
#    reads through the proxy's GLM settings on wafer/us; saved runs on open-inference fp4, reasoning effort low)
print("\n================ G  trace / fate mismatch (fresh base reads of this node vs the saved runs)")
import gzip  # noqa: E402

data = REPO / "docs" / "fable-20261204" / "data"
raw = json.load(gzip.open(data / "gepa_matrices.json.gz", "rt"))
meta = json.loads((data / "run_meta.json").read_text(encoding="utf-8"))
for ds, n in (("toolhop", 50), ("bfcl", 49)):
    runs = []
    for o in raw:
        if "error" in o:
            continue
        name = o["path"].split("/repo/runs/")[1].replace("/gepa_state.bin", "")
        m = meta.get(name, {})
        subs = o["subs"]
        if m.get("bench") != ds or "glm" not in (m.get("w") or "") or len(subs) < 4:
            continue
        if any(len(s) != n or any(x is None for x in s) for s in subs):
            continue
        runs.append((name, m.get("p"), subs))
    recs = [json.loads(x) for x in (REPO / f"docs/round-n-data/n3/{ds}.jsonl").read_text(encoding="utf-8").splitlines()]
    fresh = {}
    for r in recs:
        fresh.setdefault(r["row"], []).append(r["score"] >= 1)
    cand = [row for _, _, subs in runs for row in subs]
    saved_rate = [sum(1.0 if row[i] >= 1 else 0.0 for row in cand) / len(cand) for i in range(n)]
    seed_rate = [sum(1.0 if subs[0][i] >= 1 else 0.0 for _, _, subs in runs) / len(runs) for i in range(n)]
    fr = [sum(fresh[i]) / len(fresh[i]) for i in range(n)]
    dead = [i for i in range(n) if saved_rate[i] <= 0.05]
    never = [i for i in range(n) if saved_rate[i] == 0.0]
    print(f"{ds}: saved runs {[(p, len(s)) for _, p, s in runs]} (provider, candidates); saved seed pass rate "
          f"{sum(seed_rate) / n:.3f}, fresh base pass rate {sum(fr) / n:.3f}")
    print(f"   rows dead in the saved runs (rate <= 5 % over {len(cand)} candidate reads): {len(dead)}; of them the "
          f"fresh base program passes 3/3 on {sum(1 for i in dead if fr[i] == 1.0)}, >= 2/3 on "
          f"{sum(1 for i in dead if fr[i] >= 0.66)}, >= 1/3 on {sum(1 for i in dead if fr[i] > 0)}")
    print(f"   rows never solved by any saved candidate: {len(never)}; fresh base passes >= 1/3 on "
          f"{sum(1 for i in never if fr[i] > 0)}, 3/3 on {sum(1 for i in never if fr[i] == 1.0)}")
    sf = [i for i in range(n) if seed_rate[i] == 0.0]
    print(f"   rows the saved seed fails in every saved run: {len(sf)}; fresh base passes 3/3 on "
          f"{sum(1 for i in sf if fr[i] == 1.0)}, 0/3 on {sum(1 for i in sf if fr[i] == 0.0)}")
    ps = [c for k in keys if k[0] == ds for c in clusters[k]]
    jp = sum(1 for p in ps if p["base"] >= 0.66)
    print(f"   fate pairs whose row the fresh base passes >= 2/3 (the judged traces are mostly PASSES): {jp}/{len(ps)}")
    sub = [k for k in keys if k[0] == ds and clusters[k][0]["base"] <= 0.34]
    pp = [c for k in sub for c in clusters[k]]
    print(f"   restricted to rows the fresh base fails >= 2/3 ({len(sub)} rows, {len(pp)} pairs): AUC history "
          f"{pooled(sub, lambda p: p['rate']):.3f}, AdaMAST -n_codes {pooled(sub, lambda p: -p['ncodes']):.3f}")
sub = [k for k in keys if clusters[k][0]["base"] <= 0.34]
rng3 = random.Random(2)
bsub = [[sub[rng3.randrange(len(sub))] for _ in sub] for _ in range(NB)]
d = [pooled(s, lambda p: p["rate"]) - pooled(s, lambda p: -p["ncodes"]) for s in bsub]
print(f"pooled, rows the fresh base fails >= 2/3 ({len(sub)} rows, {sum(len(clusters[k]) for k in sub)} pairs): "
      f"history {pooled(sub, lambda p: p['rate']):.3f} {ci([pooled(s, lambda p: p['rate']) for s in bsub])}, AdaMAST "
      f"{pooled(sub, lambda p: -p['ncodes']):.3f}, difference "
      f"{pooled(sub, lambda p: p['rate']) - pooled(sub, lambda p: -p['ncodes']):+.3f} {ci(d)}")
