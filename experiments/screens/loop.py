"""G3: the failure map's evaluation plan inside a closed optimization loop (GEPA as the instance).

Per dataset, two whole GEPA runs on GLM 5.3 Flash (task and reflection), one seed:
  plain  full anchor budget, every child validated on all PARETO rows (GEPA's default); its own state also gives
         "plain at f of the budget" (the best candidate discovered by then), so no extra run is needed for it;
  map    f of the anchor budget, children read on the rows glitchmap.failmap plans (top share by pool disagreement +
         a random audit; unread rows imputed from the parent), through integrations.gepa_control.MapEvaluationPolicy.
At the end of the map run its top 3 by estimate are completed to full validation and the best real one is returned
(these rows count against its budget). For the mechanism audit, its top 5 and 5 random later candidates are completed
too (reported separately, outside the budget). DEV300 for plain@100 %, plain@f and map@f.

Called by ps.py when node.json has "mode": "loop"; one subprocess per (dataset, arm).
"""

from __future__ import annotations

import json
import math
import pickle
import random
import sys
import time
from pathlib import Path

import xm  # experiments/xm on sys.path (ps.py puts it there)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _program(bench, instr: dict):
    prog = bench.make_program()()
    for name, p in prog.named_predictors():
        if name in instr:
            p.signature = p.signature.with_instructions(instr[name])
    return prog


def run_one(cfg: dict, tag: str, ds: str, arm: str, out_root: Path) -> dict:
    fsw, dspy, bench, roles = xm.setup(ds)
    sp = xm.splits(roles, cfg.get("n_dev", 300))
    if cfg.get("val_override"):  # smoke runs only
        sp["val"] = sp["val"][: cfg["val_override"]]
    anchor =json.loads((xm.RIDER / "configs/operational" / xm.CONTRACTS[ds]).read_text())["gepa"]
    assert (
        anchor["reflection_minibatch_size"],
        anchor["candidate_selection_strategy"],
        anchor["use_merge"],
        anchor["skip_perfect_score"],
    ) == (3, "pareto", False, True), anchor
    full_budget = cfg.get("budget_override", {}).get(ds) or anchor["max_metric_calls"]
    frac = cfg["map_budget_fraction"]
    budget = full_budget if arm == "plain" else round(frac * full_budget)
    out = out_root / ds / arm
    if out.exists():
        raise SystemExit(f"{out} exists; GEPA would resume from it")
    out.mkdir(parents=True)
    task_lm = xm.make_lm(dspy, f"{tag}-{ds}-{arm}-task")
    refl_lm = xm.make_lm(dspy, f"{tag}-{ds}-{arm}-reflect_task")  # GLM reflection (not routed to a strong model)
    dspy.configure(lm=task_lm)
    threads = cfg["threads"]
    gepa_kwargs: dict = {"callbacks": []}
    policy = None
    if arm == "map":
        from glitchmap.integrations.gepa_control import MapEvaluationPolicy

        policy = MapEvaluationPolicy(top=cfg["map_top"], audit=cfg["map_audit"], warm=3, seed=cfg["seed"])
        gepa_kwargs = {"callbacks": [policy], "val_evaluation_policy": policy}
    opt = dspy.GEPA(
        metric=bench.feedback_metric(),
        max_metric_calls=budget,
        reflection_lm=refl_lm,
        reflection_minibatch_size=3,
        candidate_selection_strategy="pareto",
        use_merge=False,
        skip_perfect_score=True,
        num_threads=threads,
        failure_score=0.0,
        perfect_score=1.0,
        log_dir=str(out / "gepa"),
        track_stats=True,
        seed=cfg["seed"],
        gepa_kwargs=gepa_kwargs,
    )
    val = [bench.example(r) for r in sp["val"]]
    t0 = time.time()
    opt.compile(bench.make_program()(), trainset=[bench.example(r) for r in sp["train"]], valset=val)
    opt_s = time.time() - t0
    st = pickle.load(open(out / "gepa" / "gepa_state.bin", "rb"))
    subs, cands = st["prog_candidate_val_subscores"], st["program_candidates"]
    disc, calls = st["num_metric_calls_by_discovery"], st["total_num_evals"]
    n_val = len(sp["val"])

    def full_mean(i):
        return sum(subs[i].values()) / len(subs[i])

    def complete(i) -> int:
        """Read candidate i on its unread validation rows (fresh samples); returns the rows read."""
        miss = [k for k in range(n_val) if k not in subs[i]]
        if miss:
            s = xm.evaluate(dspy, bench, _program(bench, cands[i]), [sp["val"][k] for k in miss], threads)
            by_uid = {sp["val"][k]["_uid"]: k for k in miss}
            for uid, v in s.items():
                subs[i][by_uid[uid]] = v
        return len(miss)

    res: dict = {
        "ds": ds,
        "arm": arm,
        "budget": budget,
        "full_budget": full_budget,
        "metric_calls": calls,
        "candidates": len(cands),
        "opt_wall_s": round(opt_s),
    }
    picks: dict[str, int] = {}
    if arm == "plain":
        assert all(len(s) == n_val for s in subs)
        picks["plain@100"] = max(range(len(cands)), key=full_mean)
        early = [i for i in range(len(cands)) if disc[i] <= frac * full_budget]
        picks[f"plain@{round(100 * frac)}"] = max(early, key=full_mean)
        res["validated_per_1000_calls"] = round(1000 * (len(cands) - 1) / calls, 3)
        res["validated_per_1000_calls_at_frac"] = round(1000 * (len(early) - 1) / max(1, frac * full_budget), 3)
        res["val_best"] = {k: round(full_mean(i), 4) for k, i in picks.items()}
    else:
        est = policy.estimates(
            type(
                "S",
                (),
                {
                    "prog_candidate_val_subscores": subs,
                    "parent_program_for_candidate": st["parent_program_for_candidate"],
                },
            )()
        )
        late = [i for i in range(len(cands)) if len(subs[i]) < n_val]
        res["rows_per_later_candidate"] = round(sum(len(subs[i]) for i in late) / max(1, len(late)) / n_val, 4)
        res["validated_per_1000_calls"] = round(1000 * (len(cands) - 1) / calls, 3)
        res["plans"] = policy.plans
        top3 = sorted(est, key=lambda i: -est[i])[:3]
        c3_rows = sum(complete(i) for i in top3)
        pick = max(top3, key=full_mean)
        picks[f"map@{round(100 * frac)}"] = pick
        res["c3_rows"], res["calls_with_c3"] = c3_rows, calls + c3_rows
        # mechanism audit (outside the budget): top 5 + 5 random later candidates completed
        rng = random.Random(cfg["seed"])
        top5 = sorted(est, key=lambda i: -est[i])[:5]
        rest = [i for i in late if i not in top5]
        audited = sorted(set(top5) | set(rng.sample(rest, min(5, len(rest)))))
        audit_rows = sum(complete(i) for i in audited)
        errs = [est[i] - full_mean(i) for i in audited if i in late]
        known = [i for i in range(len(cands)) if len(subs[i]) == n_val]
        real_top3 = sorted(known, key=lambda i: -full_mean(i))[:3]
        res["audit"] = {
            "candidates": audited,
            "rows": audit_rows,
            "rmse_pp": round(100 * math.sqrt(sum(e * e for e in errs) / len(errs)), 3) if errs else None,
            "bias_pp": round(100 * sum(errs) / len(errs), 3) if errs else None,
            "returned_in_real_top3": pick in real_top3,
            "real_top3": real_top3,
            "estimates": {i: round(est[i], 4) for i in audited},
            "full": {i: round(full_mean(i), 4) for i in audited},
        }
        res["val_best"] = {k: round(full_mean(i), 4) for k, i in picks.items()}
    res["picks"] = picks
    res["dev"] = {}
    done: dict[int, float] = {}
    for k, i in picks.items():
        if i not in done:
            d = xm.evaluate(dspy, bench, _program(bench, cands[i]), sp["dev"], threads * 2)
            done[i] = sum(d.values()) / len(d)
        res["dev"][k] = round(done[i], 4)
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    log(f"{ds} {arm}: dev {res['dev']} val {res['val_best']} calls {calls} cands {len(cands)}")
    return res


def analyze(cfg: dict, results: dict) -> dict:
    """Fixed decision rule (docs/SCREENS.md, G3)."""
    f = round(100 * cfg["map_budget_fraction"])
    per, mech_ok, dev_map, dev_p50, dev_p100 = {}, True, [], [], []
    for ds in cfg["datasets"]:
        p, m = results.get((ds, "plain")), results.get((ds, "map"))
        if not p or not m or "error" in p or "error" in m:
            per[ds] = {"error": "missing run"}
            mech_ok = False
            continue
        ratio = m["validated_per_1000_calls"] / p["validated_per_1000_calls"] if p["validated_per_1000_calls"] else None
        checks = {
            "rows_le_55pct": m["rows_per_later_candidate"] <= 0.55,
            "audit_rmse_le_1.6pp": (m["audit"]["rmse_pp"] or 99) <= 1.6,
            "returned_in_real_top3": m["audit"]["returned_in_real_top3"],
            "validated_ratio_ge_1.7": (ratio or 0) >= 1.7,
        }
        mech_ok &= all(checks.values())
        dev_map.append(m["dev"][f"map@{f}"])
        dev_p50.append(p["dev"][f"plain@{f}"])
        dev_p100.append(p["dev"]["plain@100"])
        per[ds] = {
            "checks": checks,
            "validated_ratio": round(ratio, 3) if ratio else None,
            "dev": {
                f"map@{f}": m["dev"][f"map@{f}"],
                f"plain@{f}": p["dev"][f"plain@{f}"],
                "plain@100": p["dev"]["plain@100"],
            },
            "rows": m["rows_per_later_candidate"],
            "audit_rmse_pp": m["audit"]["rmse_pp"],
        }
    out = {"per_dataset": per, "mechanism_ok": mech_ok}
    if dev_map and len(dev_map) == len(cfg["datasets"]):
        mm, m50, m100 = (sum(x) / len(x) for x in (dev_map, dev_p50, dev_p100))
        out |= {
            "dev_mean": {
                "map": round(100 * mm, 2),
                f"plain@{f}": round(100 * m50, 2),
                "plain@100": round(100 * m100, 2),
            },
            "outcome_ok": mm >= m50 - 0.010 and mm >= m100 - 0.020,
        }
        out["verdict"] = (
            "ADOPT"
            if mech_ok and out["outcome_ok"]
            else ("MECHANISM OK, OUTCOME NOT" if mech_ok else "MECHANISM FAILED")
        )
    else:
        out["verdict"] = "INCOMPLETE"
    return out


if __name__ == "__main__":
    print("run through ps.py (mode loop)", file=sys.stderr)
