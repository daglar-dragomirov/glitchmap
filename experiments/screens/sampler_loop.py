"""P5a / P5b: the carried map as the proposer's guide only, inside whole GEPA runs (GLITCHMAP 2.1, after P1).

Per dataset (HotpotQA, HoVer), one whole GEPA run on GLM 5.3 Flash (task and reflection, wafer/us), one seed, with
GEPA's stock evaluator (every child read on all PARETO rows) and the same budget and settings as the G3 plain run, which
is reused as the baseline (run 3a31316f). The only change is the batch sampler:
  P5a  taskmap.make_fixability_sampler(min_hard=0): no reflection minibatch holds a training row the map calls dead
  P5b  the same with min_hard=1: every minibatch also holds at least one hard row (contested, solved <= 50 %)
Map: taskmap_<ds>_p2.json (training role; every earlier GLM run on the task), the map P2 used.

Measured (outside the budget only the two DEV300 reads):
  val_best      the best candidate's full PARETO score at the budget (GEPA's own target), vs the baseline's
  val_auc       mean over the budget of the best-so-far full PARETO score (anytime quality), vs the baseline's
  acceptance    share of proposals whose child beat its parent on the minibatch (GEPA's accept test), both runs
  composition   share of minibatch rows dead / hard, both runs (mechanism check)
  dev           DEV300 of this run's returned program and of the baseline's returned program, read in this run,
                paired by item (bootstrap 95 % interval)

Decision rule (fixed before the run, docs/SCREENS.md P5): per node, with d = val_best - baseline's on each task,
  ADOPT    mean d over the two tasks >= +1.0 pp, d >= -1.0 pp on each task, DEV lower bound >= -3 pp on each task
  NEUTRAL  not ADOPT, mean d >= -1.0 pp and DEV lower bound >= -3 pp on each task
  REJECT   otherwise
The round's winner (P5a vs P5b): the better verdict, then the higher mean d.

Called by ps.py when node.json has "mode": "sampler"; one subprocess per dataset.
"""

from __future__ import annotations

import json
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


def boot_mean(diffs: list[float], n: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    rng = random.Random(seed)
    m = sum(diffs) / len(diffs)
    bs = sorted(sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / len(diffs) for _ in range(n))
    return m, bs[int(0.025 * n)], bs[int(0.975 * n) - 1]


def trace_stats(st: dict, tm, budget: int) -> dict:
    """Acceptance, minibatch composition and the anytime curve of one GEPA state (stock evaluator: full reads)."""
    from glitchmap.taskmap import is_hard

    n_val = max(len(s) for s in st["prog_candidate_val_subscores"])  # the state's own validation size

    props = [t for t in st.get("full_program_trace") or [] if t.get("new_subsample_scores") is not None]
    acc = sum(1 for t in props if sum(t["new_subsample_scores"]) > sum(t["subsample_scores"]))
    rows = [i for t in st.get("full_program_trace") or [] for i in (t.get("subsample_ids") or [])]
    subs, disc = st["prog_candidate_val_subscores"], st["num_metric_calls_by_discovery"]
    full = [sum(s.values()) / n_val if len(s) == n_val else None for s in subs]
    # best-so-far full score as a step function of metric calls, averaged over [0, budget]
    events = sorted((disc[i], full[i]) for i in range(len(subs)) if full[i] is not None)
    best, last_x, area = None, 0, 0.0
    for x, v in events:
        x = min(x, budget)
        if best is not None:
            area += best * (x - last_x)
        best, last_x = (v if best is None else max(best, v)), x
    area += (best or 0.0) * (budget - last_x)
    return {
        "proposals": len(props),
        "accepted": acc,
        "acceptance": round(acc / len(props), 4) if props else None,
        "rows": len(rows),
        "dead_share": round(sum(tm.item_class("train", i) == "dead" for i in rows) / max(1, len(rows)), 4),
        "hard_share": round(sum(is_hard(tm, "train", i) for i in rows) / max(1, len(rows)), 4),
        "batches_with_hard": round(
            sum(any(is_hard(tm, "train", i) for i in (t.get("subsample_ids") or [])) for t in st["full_program_trace"])
            / max(1, len(st["full_program_trace"])),
            4,
        ),
        "val_best": round(max(v for v in full if v is not None), 4),
        "val_auc": round(area / budget, 4),
        "candidates": len(subs),
    }


def run_one(cfg: dict, tag: str, ds: str, out_root: Path) -> dict:
    from glitchmap.taskmap import TaskMap, make_fixability_sampler

    c = cfg["sampler"]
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
    sampler = make_fixability_sampler(tm, 3, role="train", seed=cfg["seed"], max_dead=0, min_hard=c["min_hard"])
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
        gepa_kwargs={"batch_sampler": sampler},
    )
    val = [bench.example(r) for r in sp["val"]]
    t0 = time.time()
    opt.compile(bench.make_program()(), trainset=[bench.example(r) for r in sp["train"]], valset=val)
    opt_s = time.time() - t0
    st = pickle.load(open(out / "gepa" / "gepa_state.bin", "rb"))
    cands, subs = st["program_candidates"], st["prog_candidate_val_subscores"]
    assert all(len(s) == n_val for s in subs), "stock evaluator: every candidate is read in full"
    pick = max(range(len(cands)), key=lambda i: sum(subs[i].values()))
    base_st = pickle.load(open(base_dir / "gepa" / "gepa_state.bin", "rb"))
    base_budget = base_res["budget"]
    res: dict = {
        "ds": ds,
        "budget": budget,
        "metric_calls": st["total_num_evals"],
        "opt_wall_s": round(opt_s),
        "min_hard": c["min_hard"],
        "pick": pick,
        "new": trace_stats(st, tm, budget),
        "baseline": trace_stats(base_st, tm, base_budget),
        "baseline_val_best_recorded": base_res.get("val_best", {}).get("plain@100"),
    }
    res["d_val_best_pp"] = round(100 * (res["new"]["val_best"] - res["baseline"]["val_best"]), 2)
    res["d_val_auc_pp"] = round(100 * (res["new"]["val_auc"] - res["baseline"]["val_auc"]), 2)

    # DEV300: this run's returned program and the baseline's, both read here (outside the budget)
    base_pick = base_res["picks"]["plain@100"]
    dev_new = xm.evaluate(dspy, bench, _program(bench, cands[pick]), sp["dev"], c["dev_threads"])
    dev_base = xm.evaluate(dspy, bench, _program(bench, base_st["program_candidates"][base_pick]), sp["dev"],
                           c["dev_threads"])  # fmt: skip
    (out / "dev_reads.json").write_text(json.dumps({"new": dev_new, "baseline": dev_base}))
    uids = [r["_uid"] for r in sp["dev"]]
    m, lo, hi = boot_mean([dev_new[u] - dev_base[u] for u in uids])
    res["dev"] = {
        "new_pick": round(sum(dev_new.values()) / len(uids), 4),
        "baseline_pick": round(sum(dev_base.values()) / len(uids), 4),
        "baseline_recorded": base_res["dev"]["plain@100"],
        "diff_pp": round(100 * m, 2),
        "diff_ci95_pp": [round(100 * lo, 2), round(100 * hi, 2)],
    }
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    log(f"{ds} sampler: {report(ds, res)}")
    return res


def report(ds: str, r: dict) -> str:
    n, b = r["new"], r["baseline"]
    return (f"{ds}: min_hard {r['min_hard']} calls {r['metric_calls']}/{r['budget']} candidates {n['candidates']} "
            f"(baseline {b['candidates']})  val_best {n['val_best']} vs {b['val_best']} (d {r['d_val_best_pp']} pp)  "
            f"val_auc {n['val_auc']} vs {b['val_auc']} (d {r['d_val_auc_pp']} pp)  acceptance {n['acceptance']} "
            f"({n['accepted']}/{n['proposals']}) vs {b['acceptance']} ({b['accepted']}/{b['proposals']})  "
            f"dead share {n['dead_share']} vs {b['dead_share']}  hard share {n['hard_share']} vs {b['hard_share']}  "
            f"DEV {json.dumps(r['dev'])}")  # fmt: skip


def analyze(cfg: dict, results: dict) -> dict:
    """Fixed decision rule (docs/SCREENS.md, P5)."""
    rule = cfg["sampler"]["rule"]
    per, ds_ok, d_vals = {}, True, []
    for ds in cfg["datasets"]:
        r = results.get(ds)
        if not r or "error" in r:
            per[ds] = {"error": "missing run"}
            ds_ok = False
            continue
        d_vals.append(r["d_val_best_pp"])
        per[ds] = {
            "d_val_best_pp": r["d_val_best_pp"],
            "d_val_auc_pp": r["d_val_auc_pp"],
            "acceptance": [r["new"]["acceptance"], r["baseline"]["acceptance"]],
            "dev_ci95_pp": r["dev"]["diff_ci95_pp"],
            "dev_ok": r["dev"]["diff_ci95_pp"][0] >= rule["dev_lower_pp"],
            "each_ok": r["d_val_best_pp"] >= rule["each_min_pp"],
        }
    if not ds_ok:
        return {"per_dataset": per, "verdict": "NO ANSWER"}
    mean_d = sum(d_vals) / len(d_vals)
    dev_ok = all(p["dev_ok"] for p in per.values())
    if mean_d >= rule["adopt_mean_pp"] and all(p["each_ok"] for p in per.values()) and dev_ok:
        verdict = "ADOPT"
    elif mean_d >= rule["neutral_mean_pp"] and dev_ok:
        verdict = "NEUTRAL"
    else:
        verdict = "REJECT"
    return {"per_dataset": per, "mean_d_val_best_pp": round(mean_d, 2), "verdict": verdict}


if __name__ == "__main__":
    print("run through ps.py (mode sampler)", file=sys.stderr)
