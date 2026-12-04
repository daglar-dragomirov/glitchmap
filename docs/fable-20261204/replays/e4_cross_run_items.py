"""E4: are item classes a property of the item (stable across runs, optimizers' reflection models and task models)?

All runs of one benchmark share the same validation rows in the same order (checked below through the seed program's
row vector). For HotpotQA, HoVer and IFBench: dead / contested / unanimous shares as the pool grows, their stability
across independent runs, and the items no candidate of any run ever solved.

Run: python e4_cross_run_items.py > ../out/e4_cross_run_items.txt
"""
import itertools
import json

import numpy as np
from fmlib import H, local_whole_runs, server_states

runs = [r for r in server_states() if not r["name"].startswith("loop/") or "/plain/" in r["name"]] + local_whole_runs()
runs = [r for r in runs if len(r["S"]) >= 5 and not np.isnan(r["S"]).any()]
meta = json.loads((H / "data" / "run_meta.json").read_text())


def model_of(r):
    m = meta.get(r["name"])
    return (m or {}).get("w") or "glm-5.3-flash"


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d else float("nan")


def classes(S, pass_score=1.0):
    solved = (S >= pass_score)
    dead = ~solved.any(0)
    unan = solved.all(0)
    return dead, unan, ~(dead | unan)


for bench in ("hotpotqa", "hover", "ifbench", "pupa", "livebench", "aime"):
    sub = [r for r in runs if r["bench"] == bench]
    if len(sub) < 2:
        continue
    n = sub[0]["n_val"]
    sub = [r for r in sub if r["n_val"] == n]
    print(f"===== {bench}: {len(sub)} runs, {n} validation rows; task models: " + ", ".join(f"{m} x{sum(1 for r in sub if model_of(r) == m)}" for m in sorted({model_of(r) for r in sub})))
    # same rows? correlation of the seed program's row vector between runs (same task model)
    cs = []
    for a, b in itertools.combinations(sub, 2):
        if model_of(a) == model_of(b):
            cs.append(corr(a["S"][0], b["S"][0]))
    print(f"  seed-program row vectors, pairs of runs with the same task model: mean correlation {np.nanmean(cs):.2f} (min {np.nanmin(cs):.2f}); agreement of the pass bit {np.mean([np.mean((a['S'][0] >= 1) == (b['S'][0] >= 1)) for a, b in itertools.combinations(sub, 2) if model_of(a) == model_of(b)]):.3f}")
    cx = [corr(a["S"][0], b["S"][0]) for a, b in itertools.combinations(sub, 2) if model_of(a) != model_of(b)]
    if cx:
        print(f"  seed-program row vectors across task models: mean correlation {np.nanmean(cx):.2f}")
    # class shares as the pool grows (binary metrics: pass = 1.0)
    for k in (3, 5, 10, 20):
        sh = [[c.mean() for c in classes(r["S"][:k])] for r in sub if len(r["S"]) >= k]
        if sh:
            m = np.mean(sh, 0)
            print(f"  first {k:>2} candidates ({len(sh):>2} runs): dead {100 * m[0]:4.1f} %  unanimous {100 * m[1]:4.1f} %  contested {100 * m[2]:4.1f} %")
    full = [r for r in sub if len(r["S"]) >= 10]
    # stability across independent runs: P(dead in B | dead in A), P(unanimous in B | unanimous in A), same task model
    for label, same in (("same task model", True), ("different task models", False)):
        pd, pu, pc, jd = [], [], [], []
        for a, b in itertools.permutations(full, 2):
            if (model_of(a) == model_of(b)) != same:
                continue
            da, ua, ca = classes(a["S"])
            db, ub, cb = classes(b["S"])
            if da.sum():
                pd.append((da & db).sum() / da.sum())
            if ua.sum():
                pu.append((ua & ub).sum() / ua.sum())
            if ca.sum():
                pc.append((ca & cb).sum() / ca.sum())
            # solve rate of B's pool on rows dead in A
            if da.sum():
                jd.append(float((b["S"][:, da] >= 1).mean()))
        if pd:
            print(f"  {label}: P(dead in run B | dead in run A) {100 * np.mean(pd):.0f} %   P(unanimous | unanimous) {100 * np.mean(pu):.0f} %   P(contested | contested) {100 * np.mean(pc):.0f} %   pool solve rate in B on A's dead rows {100 * np.mean(jd):.1f} %  ({len(pd)} ordered pairs)")
    # item solve rate vectors: correlation of pool solve rates between runs (item difficulty is an item property)
    rates = {r["name"]: (r["S"] >= 1).mean(0) for r in full}
    cc = [corr(rates[a["name"]], rates[b["name"]]) for a, b in itertools.combinations(full, 2) if model_of(a) == model_of(b)]
    cd = [corr(rates[a["name"]], rates[b["name"]]) for a, b in itertools.combinations(full, 2) if model_of(a) != model_of(b)]
    print(f"  correlation of per-item pool solve rates between runs: same task model {np.mean(cc):.2f}" + (f"; different task models {np.mean(cd):.2f}" if cd else ""))
    # never solved by anyone, anywhere
    for m in sorted({model_of(r) for r in sub}):
        ms = [r for r in sub if model_of(r) == m]
        allS = np.vstack([r["S"] for r in ms])
        never = ~(allS >= 1).any(0)
        always = (allS >= 1).all(0)
        rate = (allS >= 1).mean(0)
        print(f"  {m}: {len(ms)} runs, {len(allS)} candidates: never solved {never.sum()} rows ({100 * never.mean():.1f} %), solved by < 2 % of candidates {int((rate < 0.02).sum())}, always solved {always.sum()} ({100 * always.mean():.1f} %), solved by > 98 % {int((rate > 0.98).sum())}")
    allS = np.vstack([r["S"] for r in sub])
    never = np.where(~(allS >= 1).any(0))[0]
    rate = (allS >= 1).mean(0)
    print(f"  all models: {len(allS)} candidates in {len(sub)} runs: never solved {len(never)} rows ({100 * len(never) / n:.1f} %); ceiling of any program's validation score {100 * (1 - len(never) / n):.1f} %")
    print(f"  rows solved by < 2 %: {np.where(rate < 0.02)[0].tolist()}")
    best = np.mean([r["S"].mean(1).max() for r in sub if model_of(r) == 'glm-5.3-flash'])
    hard = rate < 0.02
    print(f"  mean best validation score of a GLM run {100 * best:.1f} %; share of the best programs' failures that fall on the < 2 % rows: {100 * np.mean([(r['S'][np.argmax(r['S'].mean(1))][hard] < 1).sum() / max(1, (r['S'][np.argmax(r['S'].mean(1))] < 1).sum()) for r in sub]):.0f} %")
    (H / "out" / f"e4_never_solved_{bench}.json").write_text(json.dumps({"rows_lt2pct": np.where(rate < 0.02)[0].tolist(), "rate": np.round(rate, 4).tolist()}))
    print()
