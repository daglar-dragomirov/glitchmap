"""G4u: the failure map inside a second optimizer (dspy.MIPROv2), to test that the map is not a GEPA device.

Per dataset, two whole MIPROv2 runs on GLM 5.3 Flash (prompt model and task model), one seed, identical settings:
  plain  the stock minibatch: 35 random PARETO rows per trial, their raw mean is the trial's score;
  map    35 rows the failure map plans for the trial's program (most informative unread rows + 5 random audit rows),
         and the trial's score is the map estimate: read rows as read, unread rows imputed from the best fully
         evaluated program (integrations.mipro_control.MapMinibatchEvaluator).
Full evaluations (all PARETO rows, every few trials, on the combination with the best mean trial score) are stock in
both arms, so both arms read the same number of rows. MIPROv2 returns its best fully evaluated program; DEV300 of it.

Called by ps.py when node.json has "mode": "mipro"; one subprocess per (dataset, arm).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import xm  # experiments/xm on sys.path (ps.py puts it there)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def run_one(cfg: dict, tag: str, ds: str, arm: str, out_root: Path) -> dict:
    fsw, dspy, bench, roles = xm.setup(ds)
    from glitchmap.integrations.mipro_control import MapMinibatchEvaluator, patch_mipro

    sp = xm.splits(roles, cfg.get("n_dev", 300))
    if cfg.get("val_override"):  # smoke runs only
        sp["val"] = sp["val"][: cfg["val_override"]]
        sp["train"] = sp["train"][: cfg.get("train_override", 40)]
        sp["dev"] = sp["dev"][: cfg.get("dev_override", 20)]
    out = out_root / ds / arm
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True)
    task_lm = xm.make_lm(dspy, f"{tag}-{ds}-{arm}-task")
    prompt_lm = xm.make_lm(dspy, f"{tag}-{ds}-{arm}-prompt")
    dspy.configure(lm=task_lm)
    threads = cfg["threads"]
    m = cfg["mipro"]
    val = [bench.example(r) for r in sp["val"]]
    train = [bench.example(r) for r in sp["train"]]
    ev = MapMinibatchEvaluator(val, mode=arm, audit_rows=m["audit_rows"], seed=cfg["seed"])
    restore = patch_mipro(ev)

    def metric(ex, pred, trace=None):
        return float(bench.score(ex, pred))

    opt = dspy.MIPROv2(
        metric=metric,
        prompt_model=prompt_lm,
        task_model=task_lm,
        auto=m["auto"],
        **({} if m["auto"] else {"num_candidates": m["num_candidates"]}),  # smoke runs: auto null
        max_bootstrapped_demos=m["max_bootstrapped_demos"],
        max_labeled_demos=m["max_labeled_demos"],
        num_threads=threads,
        seed=cfg["seed"],
        log_dir=str(out / "mipro"),
        track_stats=True,
        verbose=False,
    )
    t0 = time.time()
    try:
        best = opt.compile(
            bench.make_program()(),
            trainset=train,
            valset=val,
            minibatch=True,
            minibatch_size=m["minibatch_size"],
            minibatch_full_eval_steps=m["full_eval_steps"],
            **({} if m["auto"] else {"num_trials": m["num_trials"]}),
        )
    finally:
        restore()
    opt_s = time.time() - t0
    errs = ev.objective_errors()
    fulls = [e for e in ev.log if e["kind"] == "full"]
    res: dict = {
        "ds": ds,
        "arm": arm,
        "trials": sum(1 for e in ev.log if e["kind"] == "mb"),
        "full_evals": len(fulls),
        "val_rows_read": ev.calls,
        "opt_wall_s": round(opt_s),
        "val_best": round(max(e["score"] for e in fulls) / 100, 4) if fulls else None,
        "default_full": round(fulls[0]["score"] / 100, 4) if fulls else None,
        "objective_errors": errs,
        "mae_pp": round(sum(abs(e["error"]) for e in errs) / len(errs), 3) if errs else None,
        "bias_pp": round(sum(e["error"] for e in errs) / len(errs), 3) if errs else None,
    }
    d = xm.evaluate(dspy, bench, best, sp["dev"], threads * 2)
    res["dev"] = round(sum(d.values()) / len(d), 4)
    (out / "evaluator_log.json").write_text(json.dumps(ev.log, indent=0, default=str))
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    log(f"{ds} {arm}: dev {res['dev']} val_best {res['val_best']} trials {res['trials']} full {res['full_evals']} "
        f"mae {res['mae_pp']} bias {res['bias_pp']}")  # fmt: skip
    return res


def analyze(cfg: dict, results: dict) -> dict:
    """Fixed decision rule (docs/SCREENS.md, G4u)."""
    rule = cfg["rule"]
    per, errs = {}, {"plain": [], "map": []}
    dev = {"plain": [], "map": []}
    complete = True
    for ds in cfg["datasets"]:
        p, mm = results.get((ds, "plain")), results.get((ds, "map"))
        if not p or not mm or "error" in p or "error" in mm:
            per[ds] = {"error": "missing run"}
            complete = False
            continue
        for arm, r in (("plain", p), ("map", mm)):
            errs[arm] += [e["error"] for e in r["objective_errors"]]
            dev[arm].append(r["dev"])
        per[ds] = {
            "dev": {"plain": p["dev"], "map": mm["dev"]},
            "mae_pp": {"plain": p["mae_pp"], "map": mm["mae_pp"]},
            "bias_pp": {"plain": p["bias_pp"], "map": mm["bias_pp"]},
            "full_evals": {"plain": p["full_evals"], "map": mm["full_evals"]},
        }
    out: dict = {"per_dataset": per}
    n_ok = min(len(errs["plain"]), len(errs["map"])) >= rule["min_full_evals"]
    if not complete or not n_ok:
        out["verdict"] = (
            "INCOMPLETE" + ("" if complete else " (missing run)") + ("" if n_ok else " (too few full evals)")
        )
        return out

    def mae(v):
        return sum(abs(x) for x in v) / len(v)

    def bias(v):
        return sum(v) / len(v)

    mp, mm_, bp, bm = mae(errs["plain"]), mae(errs["map"]), bias(errs["plain"]), bias(errs["map"])
    mean_p, mean_m = sum(dev["plain"]) / len(dev["plain"]), sum(dev["map"]) / len(dev["map"])
    checks = {
        "mae_ratio_le": mm_ <= rule["mae_ratio"] * mp,
        "bias_not_worse": abs(bm) <= max(abs(bp), rule["bias_floor_pp"]),
        "dev_non_inferior": mean_m >= mean_p - rule["dev_margin"],
    }
    out |= {
        "pooled": {"mae_pp": {"plain": round(mp, 3), "map": round(mm_, 3)},
                   "bias_pp": {"plain": round(bp, 3), "map": round(bm, 3)},
                   "n_full_evals": {"plain": len(errs["plain"]), "map": len(errs["map"])}},
        "dev_mean": {"plain": round(100 * mean_p, 2), "map": round(100 * mean_m, 2)},
        "checks": checks,
    }  # fmt: skip
    mech = checks["mae_ratio_le"] and checks["bias_not_worse"]
    out["verdict"] = (
        "ADOPT"
        if mech and checks["dev_non_inferior"]
        else ("MECHANISM OK, OUTCOME NOT" if mech else "MECHANISM FAILED")
    )
    return out


if __name__ == "__main__":
    print("run through ps.py (mode mipro)", file=sys.stderr)
