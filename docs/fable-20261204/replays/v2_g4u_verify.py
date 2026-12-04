"""V2: recompute G4u / G4u-r headline numbers from the evaluator logs and decompose the objective error.
Input: data/g3g4.json.gz (evaluator_log.json + result.json of runs 2d5fdd6e and 2a84f65e, fetched read-only).
Run: python replays/v2_g4u_verify.py > out/v2_g4u_verify.txt
"""
import gzip, json, math
from pathlib import Path
H = Path(__file__).resolve().parent.parent
D = json.load(gzip.open(H / "data" / "g3g4.json.gz", "rt"))

def pear(a, b):
    n = len(a)
    if n < 3: return float("nan")
    ma, mb = sum(a)/n, sum(b)/n
    sa = math.sqrt(sum((x-ma)**2 for x in a)); sb = math.sqrt(sum((y-mb)**2 for y in b))
    return sum((x-ma)*(y-mb) for x, y in zip(a, b))/(sa*sb) if sa and sb else float("nan")

def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0]*len(v); i = 0
    while i < len(o):
        j = i
        while j+1 < len(o) and v[o[j+1]] == v[o[i]]: j += 1
        for k in range(i, j+1): r[o[k]] = (i+j)/2
        i = j+1
    return r

def spear(a, b): return pear(rank(a), rank(b))

# the four runs that make up the G4u-r verdict
cells = {("hotpot", "plain"): "g4ur/hotpot/plain", ("hotpot", "map"): "g4u/hotpot/map",
         ("hover", "plain"): "g4u/hover/plain", ("hover", "map"): "g4u/hover/map"}
# were the reused results copied unchanged into the G4u-r run?
for k in ("hotpot/map", "hover/plain", "hover/map"):
    a, b = D["g4u/"+k].get("result.json"), D["g4ur/"+k].get("result.json")
    print("reused", k, "identical result.json:", a == b, "identical log:", D["g4u/"+k].get("evaluator_log.json") == D["g4ur/"+k].get("evaluator_log.json"))
print()
pooled = {"plain": [], "map": []}
rows = {}
for (ds, arm), key in cells.items():
    log, res = D[key]["evaluator_log.json"], D[key]["result.json"]
    mb = [e for e in log if e["kind"] == "mb"]; full = [e for e in log if e["kind"] == "full"]
    errs_logged = [e for e in log if e.get("error")]
    # replay objective_errors() and enrich: reference at the time, order
    seen, ref, ref_score, out = {}, None, float("-inf"), []
    n_ref_changes = 0
    for t, e in enumerate(log):
        if e["kind"] == "mb":
            seen.setdefault(e["key"], []).append((t, e["score"], e.get("raw"), ref_score))
        else:
            if seen.get(e["key"]) and not e.get("error"):
                tr = seen[e["key"]]
                out.append({"t": t, "key": e["key"], "obj": sum(x[1] for x in tr)/len(tr), "raw": sum((x[2] if x[2] is not None and x[2] == x[2] else x[1]) for x in tr)/len(tr),
                            "full": e["score"], "n_mb": len(tr), "ref_at_trials": [round(x[3], 2) for x in tr], "ref_now": ref_score})
            if not e.get("error") and e["score"] > ref_score:
                ref, ref_score = e["key"], e["score"]; n_ref_changes += 1
    er = [o["obj"]-o["full"] for o in out]
    pooled[arm] += er
    mae = sum(abs(x) for x in er)/len(er); bias = sum(er)/len(er)
    rows[(ds, arm)] = out
    print(f"== {ds} {arm}: trials {len(mb)} full {len(full)} rows_read(result) {res['val_rows_read']} logged errors {[(e['kind'],e['rows']) for e in errs_logged]}")
    print(f"   full scores in order: {[round(e['score'],1) for e in full]}")
    print(f"   pairs {len(er)}  MAE {mae:.2f} (result.json {res['mae_pp']})  bias {bias:+.2f} (result.json {res['bias_pp']})  dev {res['dev']} val_best {res['val_best']} default {res['default_full']}")
    print(f"   distinct programs tried on minibatches {len(seen)}; trials per program: max {max(len(v) for v in seen.values())}, programs with >1 trial {sum(1 for v in seen.values() if len(v)>1)}")
    # constant-reference baseline: predict the reference's full score (known before the trial) for the program
    const = [o["ref_now"]-o["full"] for o in out if o["ref_now"] > float("-inf")]
    print(f"   baseline 'predict the current reference score': MAE {sum(abs(x) for x in const)/len(const):.2f} bias {sum(const)/len(const):+.2f} (n {len(const)})")
    # shrink the raw minibatch mean toward the reference with weight 35/300 per trial read (what random rows + the same imputation would give in expectation)
    sh = []
    for o in out:
        w = min(1.0, 35*o["n_mb"]/300)
        r0 = sum(o["ref_at_trials"])/len(o["ref_at_trials"])
        sh.append(r0 + w*(o["raw"]-r0) - o["full"])
    print(f"   baseline 'raw minibatch mean shrunk to the reference by rows read/300' (random rows, same imputation, expectation): MAE {sum(abs(x) for x in sh)/len(sh):.2f} bias {sum(sh)/len(sh):+.2f}")
    print(f"   ranking of the {len(out)} fully evaluated programs: Pearson(obj, full) {pear([o['obj'] for o in out],[o['full'] for o in out]):+.2f}  Spearman {spear([o['obj'] for o in out],[o['full'] for o in out]):+.2f};"
          f"  Pearson(raw mb mean, full) {pear([o['raw'] for o in out],[o['full'] for o in out]):+.2f} Spearman {spear([o['raw'] for o in out],[o['full'] for o in out]):+.2f}")
    for o in out:
        print(f"     t{o['t']:>3} obj {o['obj']:6.2f} raw {o['raw']:6.2f} full {o['full']:6.2f} err {o['obj']-o['full']:+6.2f} n_mb {o['n_mb']} ref@trial {o['ref_at_trials']} ")
    # all minibatch trials: objective value vs the reference in force (non-stationarity of the map objective)
    if arm == "map":
        refs = sorted({round(x[3], 2) for v in seen.values() for x in v})
        for r in refs:
            sc = [x[1] for v in seen.values() for x in v if round(x[3], 2) == r]
            rw = [x[2] for v in seen.values() for x in v if round(x[3], 2) == r and x[2] is not None and x[2] == x[2]]
            print(f"   trials under reference {r:6.2f}: n {len(sc):>2}  objective mean {sum(sc)/len(sc):6.2f} sd {math.sqrt(sum((x-sum(sc)/len(sc))**2 for x in sc)/len(sc)):5.2f} range [{min(sc):.1f}, {max(sc):.1f}]   raw mean {sum(rw)/max(1,len(rw)):6.2f}")
    else:
        sc = [x[1] for v in seen.values() for x in v]
        print(f"   plain trials: n {len(sc)} objective mean {sum(sc)/len(sc):.2f} sd {math.sqrt(sum((x-sum(sc)/len(sc))**2 for x in sc)/len(sc)):.2f} range [{min(sc):.1f}, {max(sc):.1f}]")
    print()
for arm in ("plain", "map"):
    v = pooled[arm]
    print(f"POOLED {arm}: n {len(v)}  MAE {sum(abs(x) for x in v)/len(v):.2f}  bias {sum(v)/len(v):+.2f}")
dev = {a: [D[cells[(ds, a)]]["result.json"]["dev"] for ds in ("hotpot", "hover")] for a in ("plain", "map")}
print("DEV mean plain", round(100*sum(dev["plain"])/2, 2), "map", round(100*sum(dev["map"])/2, 2))
# sign structure of the map errors: split by whether the reference in force at the trial was the default program
for ds in ("hotpot", "hover"):
    out = rows[(ds, "map")]; d0 = D[cells[(ds, "map")]]["result.json"]["default_full"]*100
    early = [o["obj"]-o["full"] for o in out if abs(o["ref_at_trials"][0]-d0) < 0.01]
    late = [o["obj"]-o["full"] for o in out if abs(o["ref_at_trials"][0]-d0) >= 0.01]
    f = lambda v: (f"n {len(v)} MAE {sum(abs(x) for x in v)/len(v):.2f} bias {sum(v)/len(v):+.2f}" if v else "n 0")
    print(f"{ds} map: selected while the reference was the default program: {f(early)};  later: {f(late)}")
