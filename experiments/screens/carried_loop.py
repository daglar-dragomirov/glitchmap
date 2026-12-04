"""P2: GEPA's second run on a task, with the task map carried from the earlier runs (GLITCHMAP 2.1).

Per dataset (HotpotQA, HoVer), one whole GEPA run on GLM 5.3 Flash (task and reflection, wafer/us), one seed, the same
metric-call budget and settings as the G3 plain run, which is reused as the baseline (run 3a31316f):
  evaluator  integrations.gepa_control.CarriedMapPolicy: from the first proposal on, a new candidate is read on the
             rows the carried map calls contested or unknown plus a random 15 % audit of the dead and settled rows;
             its score is the parent's completed vector plus a James-Stein shrunk audit shift; the completed vector
             is written into GEPA's state, so the Pareto fronts and the returned program see every row;
  proposer   taskmap.make_fixability_sampler: a reflection minibatch never holds a training row the map calls dead;
  map        taskmap_<ds>_p2.json (every earlier GLM run on the task, G3 included); rows read here are added.
The run returns GEPA's best candidate by estimate. Then, outside the budget:
  * 8 random sparsely read candidates are read in full on PARETO (estimate error);
  * every candidate of this run and of the baseline run is read on DEV300 (candidate x item matrices).

Decision rule (fixed before the run, docs/SCREENS.md P2), on both tasks:
  (i)   validated candidates per 1,000 metric calls >= 1.6 x the baseline's
  (ii)  rmse of the estimate against the full read of the 8 candidates <= 2.0 pp
  (iii) share of iterations whose selected parent is the seed <= the baseline's + 10 pp
  (iv)  paired-by-item DEV300 difference of the returned programs (this run - baseline plain@100): lower 95 % bound
        >= -3 pp
PASS iff all four hold on both tasks; (i) or (ii) failing on either task = STOP the evaluator consumer.

Called by ps.py when node.json has "mode": "carried"; one subprocess per dataset.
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

HERE = Path(__file__).resolve().parent


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _program(bench, instr: dict):
    prog = bench.make_program()()
    for name, p in prog.named_predictors():
        if name in instr:
            p.signature = p.signature.with_instructions(instr[name])
    return prog


def seed_parent_share(st: dict) -> float:
    sel = [e.get("selected_program_candidate") for e in st.get("full_program_trace") or []]
    sel = [s for s in sel if s is not None]
    return sum(1 for s in sel if s == 0) / len(sel) if sel else float("nan")


def boot_mean(diffs: list[float], n: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    rng = random.Random(seed)
    m = sum(diffs) / len(diffs)
    bs = sorted(sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / len(diffs) for _ in range(n))
    return m, bs[int(0.025 * n)], bs[int(0.975 * n) - 1]


def run_one(cfg: dict, tag: str, ds: str, out_root: Path) -> dict:
    from glitchmap.integrations.gepa_control import CarriedMapPolicy
    from glitchmap.taskmap import TaskMap, make_fixability_sampler

    c = cfg["carried"]
    fsw, dspy, bench, roles = xm.setup(ds)
    sp = xm.splits(roles, cfg.get("n_dev", 300))
    if cfg.get("val_override"):  # smoke runs only
        sp["val"] = sp["val"][: cfg["val_override"]]
        sp["dev"] = sp["dev"][: cfg.get("dev_override", 20)]
    anchor = json.loads((xm.RIDER / "configs/operational" / xm.CONTRACTS[ds]).read_text())["gepa"]
    budget = cfg.get("budget_override", {}).get(ds) or anchor["max_metric_calls"]
    base_dir = Path(c["baseline"][ds])
    base_res = json.loads((base_dir / "result.json").read_text())
    assert cfg.get("budget_override") or base_res["budget"] == budget, (base_res["budget"], budget)
    out = out_root / ds
    if out.exists():
        raise SystemExit(f"{out} exists; GEPA would resume from it")
    out.mkdir(parents=True)
    tm = TaskMap.load(HERE / "data" / f"taskmap_{ds}_p2.json")
    n_val = len(sp["val"])
    task_lm = xm.make_lm(dspy, f"{tag}-{ds}-task")
    refl_lm = xm.make_lm(dspy, f"{tag}-{ds}-reflect_task")
    dspy.configure(lm=task_lm)
    threads = cfg["threads"]
    policy = CarriedMapPolicy(tm, run_id=f"{tag}-{ds}", audit=c["audit"], min_audit=c["min_audit"], shrink="js",
                              seed=cfg["seed"])  # fmt: skip
    sampler = make_fixability_sampler(tm, 3, role="train", seed=cfg["seed"])
    opt = dspy.GEPA(
        metric=bench.feedback_metric(),
        max_metric_calls=budget,
        reflection_lm=refl_lm,
        reflection_minibatch_size=None,  # the batch sampler sets it (3)
        candidate_selection_strategy="pareto",
        use_merge=False,
        skip_perfect_score=True,
        num_threads=threads,
        failure_score=0.0,
        perfect_score=1.0,
        log_dir=str(out / "gepa"),
        track_stats=True,
        seed=cfg["seed"],
        gepa_kwargs={"callbacks": [policy], "val_evaluation_policy": policy, "batch_sampler": sampler},
    )
    val = [bench.example(r) for r in sp["val"]]
    t0 = time.time()
    opt.compile(bench.make_program()(), trainset=[bench.example(r) for r in sp["train"]], valset=val)
    opt_s = time.time() - t0
    st = pickle.load(open(out / "gepa" / "gepa_state.bin", "rb"))
    cands, calls = st["program_candidates"], st["total_num_evals"]
    reads = {i: dict(policy.read_rows.get(i, {})) for i in range(len(cands))}
    est = dict(policy._est)
    (out / "policy.json").write_text(json.dumps({"read_rows": {i: list(r) for i, r in reads.items()}, "estimates": est,
                                                 "plans": policy.plans, "estimates_log": policy.estimates_log},
                                                default=str))  # fmt: skip
    tm.save(out / f"taskmap_{ds}_after.json")
    pick = max(est, key=lambda i: (est[i], len(reads[i])))
    sparse = [i for i in range(len(cands)) if len(reads[i]) < n_val]
    res: dict = {
        "ds": ds,
        "budget": budget,
        "metric_calls": calls,
        "candidates": len(cands),
        "opt_wall_s": round(opt_s),
        "validated_per_1000_calls": round(1000 * (len(cands) - 1) / calls, 3),
        "baseline_validated_per_1000_calls": base_res["validated_per_1000_calls"],
        "rows_per_sparse_candidate": round(sum(len(reads[i]) for i in sparse) / max(1, len(sparse)) / n_val, 4),
        "sparse_candidates": len(sparse),
        "seed_parent_share": round(seed_parent_share(st), 4),
        "pick": pick,
        "pick_estimate": round(est[pick], 4),
    }
    base_st = pickle.load(open(base_dir / "gepa" / "gepa_state.bin", "rb"))
    res["baseline_seed_parent_share"] = round(seed_parent_share(base_st), 4)

    # (ii) estimate error: 8 random sparse candidates read in full (outside the budget)
    rng = random.Random(cfg["seed"])
    audited = sorted(rng.sample(sparse, min(c["audit_candidates"], len(sparse))))
    full: dict[int, float] = {}
    for i in audited:
        miss = [k for k in range(n_val) if k not in reads[i]]
        s = xm.evaluate(dspy, bench, _program(bench, cands[i]), [sp["val"][k] for k in miss], threads)
        by_uid = {sp["val"][k]["_uid"]: k for k in miss}
        vec = dict(reads[i]) | {by_uid[u]: v for u, v in s.items()}
        full[i] = sum(vec.values()) / n_val
    errs = [est[i] - full[i] for i in audited]
    res["audit"] = {
        "candidates": audited,
        "rmse_pp": round(100 * math.sqrt(sum(e * e for e in errs) / len(errs)), 3) if errs else None,
        "bias_pp": round(100 * sum(errs) / len(errs), 3) if errs else None,
        "estimates": {i: round(est[i], 4) for i in audited},
        "full": {i: round(full[i], 4) for i in audited},
    }

    # DEV300 matrices: every candidate of this run and of the baseline run (outside the budget)
    dev_threads = c["dev_threads"]
    base_cands = base_st["program_candidates"]

    def dev_matrix(cs, name):
        rows = {}
        for i, cand in enumerate(cs):
            rows[i] = xm.evaluate(dspy, bench, _program(bench, cand), sp["dev"], dev_threads)
            log(f"{ds} dev {name} {i}/{len(cs)}: {sum(rows[i].values()) / len(rows[i]):.4f}")
        return rows

    dev_new = dev_matrix(cands, "carried")
    dev_base = dev_matrix(base_cands, "baseline")
    (out / "dev_matrices.json").write_text(json.dumps({"carried": dev_new, "baseline": dev_base}))
    base_pick = base_res["picks"]["plain@100"]
    uids = [r["_uid"] for r in sp["dev"]]
    diffs = [dev_new[pick][u] - dev_base[base_pick][u] for u in uids]
    m, lo, hi = boot_mean(diffs)
    res["dev"] = {
        "carried_pick": round(sum(dev_new[pick].values()) / len(uids), 4),
        "baseline_plain100": round(sum(dev_base[base_pick].values()) / len(uids), 4),
        "baseline_plain100_recorded": base_res["dev"]["plain@100"],
        "diff_pp": round(100 * m, 2),
        "diff_ci95_pp": [round(100 * lo, 2), round(100 * hi, 2)],
        "baseline_pick": base_pick,
    }
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    log(f"{ds} carried: {json.dumps({k: res[k] for k in ('validated_per_1000_calls', 'seed_parent_share')})} "
        f"audit {res['audit']['rmse_pp']} pp dev {res['dev']}")  # fmt: skip
    return res


def analyze(cfg: dict, results: dict) -> dict:
    """Fixed decision rule (docs/SCREENS.md, P2)."""
    rule = cfg["carried"]["rule"]
    per, all_ok, stop = {}, True, False
    for ds in cfg["datasets"]:
        r = results.get(ds)
        if not r or "error" in r:
            per[ds] = {"error": "missing run"}
            all_ok = False
            continue
        ratio = r["validated_per_1000_calls"] / r["baseline_validated_per_1000_calls"]
        checks = {
            "i_throughput": ratio >= rule["throughput_ratio"],
            "ii_rmse": (r["audit"]["rmse_pp"] if r["audit"]["rmse_pp"] is not None else 99) <= rule["rmse_pp"],
            "iii_seed_parent": r["seed_parent_share"] <= r["baseline_seed_parent_share"] + rule["seed_share_margin"],
            "iv_dev": r["dev"]["diff_ci95_pp"][0] >= rule["dev_lower_pp"],
        }
        all_ok &= all(checks.values())
        stop |= not (checks["i_throughput"] and checks["ii_rmse"])
        per[ds] = {
            "checks": checks,
            "throughput_ratio": round(ratio, 3),
            "rmse_pp": r["audit"]["rmse_pp"],
            "seed_share": [r["seed_parent_share"], r["baseline_seed_parent_share"]],
            "dev": r["dev"],
        }
    verdict = "PASS" if all_ok else ("STOP EVALUATOR CONSUMER" if stop else "FAIL")
    return {"per_dataset": per, "verdict": verdict}


if __name__ == "__main__":
    print("run through ps.py (mode carried)", file=sys.stderr)
