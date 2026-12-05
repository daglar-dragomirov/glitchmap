"""X4: could the fixed rules of P2, P5a and P5b separate a real effect from none?

Part A. Run-to-run spread of GEPA's best PARETO score for the same task, model, budget and settings (saved RIDER-4D
        anchors + the G3 plain run). The sampler runs were each compared with ONE baseline run per task.
Part B. The same baseline program read again on DEV300 in three later nodes: the read-to-read spread.
Part C. Monte Carlo of the DEV clause "lower 95 % bound of the paired DEV difference >= -3 pp on BOTH tasks" and of
        the whole ADOPT rule of P5, for a true effect of 0, +1, +2, +3 pp.
        Paired standard errors are taken from the intervals the runs printed (half-width / 1.96).
No model call.
"""
import json, math, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "fable-20261204" / "replays"))
from fmlib import server_states
meta = json.loads((H.parent / "fable-20261204" / "data" / "run_meta.json").read_text())

print("=== A. best full PARETO score of complete, full-budget GLM GEPA runs (stock settings) ===")
sd_best = {}
for bench, budget in (("hotpotqa", 6871), ("hover", 7051), ("ifbench", 3593)):
    rows = []
    for r in server_states():
        m = meta.get(r["name"], {})
        loop_plain = r["name"].startswith("loop/") and "/plain/" in r["name"]
        if r["bench"] != bench or not (loop_plain or (m.get("w") == "glm-5.3-flash" and m.get("budget") == budget)): continue
        if "agent" in r["name"] or "rider" in r["name"] or "highprop" in r["name"]: continue   # other programs / other proposer settings
        S = r["S"]
        if np.isnan(S).any() or r["total"] < 0.95 * budget: continue
        rows.append((r["name"], m.get("p", "wafer/us"), len(S), 100 * S.mean(1).max(), 100 * S[0].mean()))
    for x in rows: print(f"  {bench:<9}{x[0][:52]:<54}{x[1]:<20} K={x[2]:<3} best {x[3]:.2f}  seed {x[4]:.2f}")
    b = np.array([x[3] for x in rows]); s = np.array([x[4] for x in rows])
    if len(b) > 1:
        sd_best[bench] = b.std(ddof=1)
        print(f"  -> {bench}: n {len(b)} runs, best mean {b.mean():.2f}, sd {b.std(ddof=1):.2f} pp; the SAME seed program's score: sd {s.std(ddof=1):.2f} pp")
        print(f"     sd of a difference between two such runs: {math.sqrt(2)*b.std(ddof=1):.2f} pp")
print("  (providers differ between runs: gmicloud, open-inference, wafer/us; the spread is an upper bound for one provider)")

print("\n=== B. one program, DEV300, read in different nodes (from the result blocks) ===")
dev = {"hotpot (G3 plain pick 21)": [77.33, 78.33, 76.67, 76.00], "hover (G3 plain pick 22)": [71.33, 69.33, 69.00, 70.00]}
for k, v in dev.items():
    v = np.array(v); print(f"  {k}: reads {v.tolist()} -> mean {v.mean():.2f}, sd {v.std(ddof=1):.2f} pp (G3, P2, P5b, P5a)")

print("\n=== C. the DEV clause and the ADOPT rule under known truths ===")
# paired se from printed intervals: P2 hotpot [-3.33, 2.67], hover [-8.0, 2.0]; P5b [-4.33, 2.0], [-1.33, 7.67]; P5a [-2.33, 4.33], [-6.0, 3.33]
hw = {"hotpot": np.mean([(2.67 + 3.33) / 2, (2.0 + 4.33) / 2, (4.33 + 2.33) / 2]), "hover": np.mean([(2.0 + 8.0) / 2, (7.67 + 1.33) / 2, (3.33 + 6.0) / 2])}
se = {k: v / 1.96 for k, v in hw.items()}
print(f"  paired DEV300 interval half-width: hotpot {hw['hotpot']:.2f} pp, hover {hw['hover']:.2f} pp  (se {se['hotpot']:.2f}, {se['hover']:.2f})")
print(f"  => the clause 'lower bound >= -3' needs an OBSERVED difference >= {hw['hotpot']-3:+.2f} pp (hotpot) and >= {hw['hover']-3:+.2f} pp (hover)")
rng = np.random.default_rng(0); N = 200000
print(f"\n  {'true DEV effect':<17}{'run-to-run sd of DEV diff':<27}{'P(hotpot ok)':>13}{'P(hover ok)':>13}{'P(both ok)':>12}")
for run_sd in (0.0, 2.0, 3.0):
    for eff in (0.0, 1.0, 2.0, 3.0):
        d_h = eff + rng.normal(0, run_sd, N) + rng.normal(0, se["hotpot"], N)
        d_v = eff + rng.normal(0, run_sd, N) + rng.normal(0, se["hover"], N)
        ok_h = d_h - hw["hotpot"] >= -3; ok_v = d_v - hw["hover"] >= -3
        print(f"  {eff:+.1f} pp          {run_sd:<27.1f}{100*ok_h.mean():>12.1f}%{100*ok_v.mean():>12.1f}%{100*(ok_h & ok_v).mean():>11.1f}%")
print("  run-to-run sd 0.0 = the two programs are THE SAME program read twice (an A/A test).")

print("\n  P5 ADOPT = mean d(best PARETO) >= +1.0, each d >= -1.0, and the DEV clause on both tasks.")
print(f"  d(best PARETO) of two runs: sd of a difference taken as sqrt(2) x {{1.5, 2.5}} pp; DEV run-to-run sd 2.0")
print(f"  {'true effect on PARETO and DEV':<32}{'sd best':>8}{'P(PARETO part)':>16}{'P(ADOPT)':>10}{'P(NEUTRAL)':>12}{'P(REJECT)':>11}")
for sdb in (1.5, 2.5):
    for eff in (0.0, 0.1, 1.0, 2.0, 3.0):
        dh = eff + rng.normal(0, math.sqrt(2) * sdb, N); dv = eff + rng.normal(0, math.sqrt(2) * sdb, N)
        par = ((dh + dv) / 2 >= 1.0) & (dh >= -1) & (dv >= -1)
        neu_par = ((dh + dv) / 2 >= -1.0)
        d_h = eff + rng.normal(0, 2.0, N) + rng.normal(0, se["hotpot"], N); d_v = eff + rng.normal(0, 2.0, N) + rng.normal(0, se["hover"], N)
        devok = (d_h - hw["hotpot"] >= -3) & (d_v - hw["hover"] >= -3)
        adopt = par & devok; neutral = (~adopt) & neu_par & devok
        print(f"  {eff:+.1f} pp{'':<25}{sdb:>8.1f}{100*par.mean():>15.1f}%{100*adopt.mean():>9.1f}%{100*neutral.mean():>11.1f}%{100*(1-adopt.mean()-neutral.mean()):>10.1f}%")

print("\n=== D. the four sampler comparisons share two baseline runs ===")
d = {"P5a hotpot": 2.34, "P5a hover": 0.0, "P5b hotpot": 1.34, "P5b hover": 3.0}
for k, v in d.items():
    b = "hotpotqa" if "hotpot" in k else "hover"
    s = sd_best.get(b, float("nan"))
    print(f"  {k}: d = {v:+.2f} pp = {v/(math.sqrt(2)*s):+.2f} sd of a run-to-run difference ({math.sqrt(2)*s:.2f} pp)")
print("  'best PARETO >= baseline in 4 of 4' rests on 2 independent baseline draws, both below the mean of the saved anchors (A).")
