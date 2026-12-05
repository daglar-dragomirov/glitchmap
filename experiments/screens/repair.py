"""P1: randomized repair test. Is a parent's failure on a hard training row repaired more often than on a dead one?

The observational split in saved GEPA traces (repair 5.1 % on dead rows against 29 % on hard rows, E9 of
docs/GLITCHMAP-FABLE-ANALYSIS-20261204.md) could come from the parents: a parent that fails mostly on dead rows is
also a parent that is hard to improve. Here the rows are assigned at random, with the parent held fixed.

Per dataset (HotpotQA, HoVer), `proposals_per_arm` x 2 single GEPA proposals. For proposal j (seeded, independent):
  parent  a candidate of the G3 plain run on that dataset, drawn uniformly (its saved GEPA state);
  arm     a coin flip: "dead": 3 FIT rows from the dead pool; "hard": 1 row from the hard pool + 2 rows from the
          non-dead pool. Classes from the carried map WITHOUT the G3 plain run (taskmap_<ds>_p1.json):
          dead = solved in <= 5 % of >= 6 earlier observations, hard = 5-50 %;
  then exactly GEPA's step: the parent runs on the 3 rows with traces (re-drawn within the arm, up to 8 times, while
  it passes all three, as GEPA skips perfect minibatches); GEPA's own reflective dataset for one component (round
  robin over the program's predictors); GEPA's own proposer with GLM as the reflection model writes the child; the
  child runs on the same 3 rows.
  repair  for each row the parent failed: does the child solve it?  (rows classed by the map, not by the arm)

Decision rule (fixed before the run, docs/SCREENS.md P1): SUPPORTED if on both tasks repair(hard) >= 2 x
repair(dead), the 95 % bootstrap interval of the ratio is above 1, and repair(dead) <= 10 %. If repair(dead) > 15 % on
either task the proposer consumer (fixability) is dropped. Otherwise NOT SUPPORTED. Bootstrap over proposals.

N2 (P1-null, "rerun": true in node.json): after the child, the UNCHANGED parent is read again on the same 3 rows
(dspy and proxy caches are off, so this is a fresh sample). For every row the parent failed, the child's outcome and
the re-read's outcome are paired. d(class) = repair(child) - flip(re-read) is the proposer's own share. Decision rule
(fixed before the run, docs/SCREENS.md N2): REPAIR iff on both tasks d(hard) >= 5 pp with a 95 % bootstrap lower bound
(over proposals) > 0 and d(hard) >= 2 x d(dead); otherwise FLIP PREDICTION.

Called by ps.py when node.json has "mode": "repair"; one subprocess per dataset.
"""

from __future__ import annotations

import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import xm  # experiments/xm on sys.path (ps.py puts it there)

HERE = Path(__file__).resolve().parent


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def pools(tm, n_train: int) -> dict[str, list[int]]:
    dead, hard, live = [], [], []
    for k in range(n_train):
        s = tm.stats.get("train", {}).get(k)
        if s is None or s.n < 6:
            continue
        if s.rate <= 0.05:
            dead.append(k)
        else:
            live.append(k)
            if s.rate <= 0.5:
                hard.append(k)
    return {"dead": dead, "hard": hard, "live": live}


def row_class(tm, k: int) -> str:
    s = tm.stats.get("train", {}).get(k)
    if s is None or s.n < 6:
        return "unknown"
    return "dead" if s.rate <= 0.05 else ("hard" if s.rate <= 0.5 else "easy")


def draw(rng: random.Random, arm: str, pl: dict) -> list[int]:
    if arm == "dead":
        return rng.sample(pl["dead"], 3)
    first = rng.choice(pl["hard"])
    return [first, *rng.sample([k for k in pl["live"] if k != first], 2)]


def run_one(cfg: dict, tag: str, ds: str, out_root: Path) -> dict:
    import pickle

    from glitchmap.taskmap import TaskMap

    p1 = cfg["repair"]
    fsw, dspy, bench, roles = xm.setup(ds)
    from dspy.teleprompt.gepa.gepa_utils import DspyAdapter

    sp = xm.splits(roles, cfg.get("n_dev", 300))
    out = out_root / ds
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True)
    tm = TaskMap.load(HERE / "data" / f"taskmap_{ds}_p1.json")
    n_train = len(sp["train"])
    assert n_train == 150, n_train
    pl = pools(tm, n_train)
    log(f"{ds}: pools dead {len(pl['dead'])} hard {len(pl['hard'])} live {len(pl['live'])}")
    st = pickle.load(open(p1["parent_states"][ds], "rb"))
    cands = st["program_candidates"]

    task_lm = xm.make_lm(dspy, f"{tag}-{ds}-task")
    refl_lm = xm.make_lm(dspy, f"{tag}-{ds}-reflect_task")
    dspy.configure(lm=task_lm)
    student = bench.make_program()()
    metric = bench.feedback_metric()

    def feedback_fn_creator(pred_name, predictor):  # as dspy.GEPA.compile builds it
        def feedback_fn(predictor_output, predictor_inputs, module_inputs, module_outputs, captured_trace):
            o = metric(module_inputs, module_outputs, captured_trace, pred_name,
                       [(predictor, predictor_inputs, predictor_output)])  # fmt: skip
            if hasattr(o, "feedback"):
                if o["feedback"] is None:
                    o["feedback"] = f"This trajectory got a score of {o['score']}."
                return o
            return dict(score=o, feedback=f"This trajectory got a score of {o}.")

        return feedback_fn

    preds = list(student.named_predictors())
    comps = [k for k, _ in preds]

    def adapter():
        prog = bench.make_program()()
        return DspyAdapter(
            student_module=prog,
            metric_fn=metric,
            feedback_map={k: feedback_fn_creator(k, v) for k, v in prog.named_predictors()},
            failure_score=0.0,
            num_threads=3,
            rng=random.Random(0),
            reflection_lm=refl_lm,
            reflection_minibatch_size=3,
        )

    train = [bench.example(r) for r in sp["train"]]
    n = p1["proposals_per_arm"]
    master = random.Random(f"{cfg['seed']}|{ds}")
    arms = ["dead"] * n + ["hard"] * n
    master.shuffle(arms)  # coin flips with exactly n per arm
    specs = [{"j": j, "arm": a, "parent": master.randrange(len(cands)), "seed": master.randrange(1 << 30)}
             for j, a in enumerate(arms)]  # fmt: skip
    results: list[dict] = []
    lock = threading.Lock()
    fh = open(out / "proposals.jsonl", "w")

    def one(spec: dict) -> None:
        rng = random.Random(spec["seed"])
        ad = adapter()
        cand = cands[spec["parent"]]
        comp = comps[(spec["parent"] + spec["j"]) % len(comps)]
        rec = {**spec, "component": comp}
        try:
            for attempt in range(8):
                rows = draw(rng, spec["arm"], pl)
                eb = ad.evaluate([train[k] for k in rows], cand, capture_traces=True)
                if any(s < 1.0 for s in eb.scores):
                    break
            rec |= {"rows": rows, "draws": attempt + 1, "parent_scores": list(eb.scores),
                    "classes": [row_class(tm, k) for k in rows]}  # fmt: skip
            if all(s >= 1.0 for s in eb.scores):
                rec["skipped"] = "parent passed all rows in 8 draws"
            else:
                rd = ad.make_reflective_dataset(cand, eb, [comp])
                new = None
                for _ in range(3):
                    try:
                        new = ad.propose_new_texts(cand, rd, [comp])
                        break
                    except Exception as e:
                        rec.setdefault("proposal_errors", []).append(f"{type(e).__name__}: {str(e)[:120]}")
                if new is None or comp not in new:
                    rec["skipped"] = "proposal failed 3 times"
                else:
                    child = {**cand, comp: new[comp]}
                    ec = ad.evaluate([train[k] for k in rows], child, capture_traces=False)
                    rec |= {"child_scores": list(ec.scores), "instruction_changed": new[comp] != cand[comp]}
                    if p1.get("rerun"):  # N2: the null - the unchanged parent read again on the same rows (no cache)
                        er = ad.evaluate([train[k] for k in rows], cand, capture_traces=False)
                        rec["rerun_scores"] = list(er.scores)
        except Exception as e:  # a failed proposal is recorded, never silently dropped
            rec["skipped"] = f"error {type(e).__name__}: {str(e)[:200]}"
        with lock:
            results.append(rec)
            fh.write(json.dumps(rec, default=str) + "\n")
            fh.flush()
            if len(results) % 20 == 0:
                log(f"{ds}: {len(results)}/{len(specs)} proposals")

    with ThreadPoolExecutor(p1["parallel_proposals"]) as pool:
        list(pool.map(one, specs))
    fh.close()
    res = summarize(sorted(results, key=lambda r: r["j"]), cfg)
    res |= {"ds": ds, "pools": {k: len(v) for k, v in pl.items()}, "parents": len(cands)}
    (out / "result.json").write_text(json.dumps(res, indent=1))
    log(f"{ds}: {json.dumps(res['repair'])}")
    return res


def cells(recs: list[dict]) -> list[tuple[int, str, int]]:
    """(proposal index, row class, repaired 0/1) for every row the parent failed."""
    out = []
    for r in recs:
        if "child_scores" not in r:
            continue
        for c, ps, cs in zip(r["classes"], r["parent_scores"], r["child_scores"], strict=True):
            if ps < 1.0:
                out.append((r["j"], c, int(cs >= 1.0)))
    return out


def summarize(recs: list[dict], cfg: dict) -> dict:
    cl = cells(recs)
    by_j: dict[int, list] = {}
    for j, c, rep in cl:
        by_j.setdefault(j, []).append((c, rep))
    js = sorted(by_j)

    def rate(sample, cls):
        num = den = 0
        for j in sample:
            for c, rep in by_j[j]:
                if c == cls:
                    num += rep
                    den += 1
        return num / den if den else float("nan"), den

    point = {c: rate(js, c) for c in ("dead", "hard", "easy", "unknown")}
    rng = random.Random(0)
    ratios = []
    for _ in range(4000):
        s = [js[rng.randrange(len(js))] for _ in js]
        d, h = rate(s, "dead")[0], rate(s, "hard")[0]
        ratios.append(h / d if d > 0 else float("inf"))
    ratios.sort()
    lo, hi = ratios[int(0.025 * len(ratios))], ratios[int(0.975 * len(ratios)) - 1]
    d, h = point["dead"][0], point["hard"][0]
    by_arm = {a: sum(1 for r in recs if r["arm"] == a and "child_scores" in r) for a in ("dead", "hard")}
    null = paired_null(recs) if any("rerun_scores" in r for r in recs) else None
    return {
        **({"null": null} if null else {}),
        "proposals": len(recs),
        "completed": by_arm,
        "skipped": sum(1 for r in recs if "skipped" in r),
        "repair": {c: {"rate_pct": round(100 * v[0], 2), "failed_rows": v[1]} for c, v in point.items()},
        "ratio_hard_over_dead": round(h / d, 3) if d > 0 else None,
        "ratio_ci95": [round(lo, 3), round(hi, 3) if hi != float("inf") else None],
        "accepted": {
            a: sum(
                1
                for r in recs
                if r["arm"] == a and "child_scores" in r and sum(r["child_scores"]) > sum(r["parent_scores"])
            )
            for a in ("dead", "hard")
        },
    }


def paired_null(recs: list[dict], n_boot: int = 4000) -> dict:
    """N2: per row class, child repair vs re-read flip on the same failed rows; bootstrap over proposals."""
    by_j: dict[int, list[tuple[str, int, int]]] = {}
    for r in recs:
        if "child_scores" not in r or "rerun_scores" not in r:
            continue
        for c, ps, cs, rs in zip(r["classes"], r["parent_scores"], r["child_scores"], r["rerun_scores"], strict=True):
            if ps < 1.0:
                by_j.setdefault(r["j"], []).append((c, int(cs >= 1.0), int(rs >= 1.0)))
    js = sorted(by_j)

    def stat(sample, cls):
        n = ch = rr = 0
        for j in sample:
            for c, a, b in by_j[j]:
                if c == cls:
                    n += 1
                    ch += a
                    rr += b
        return (ch / n, rr / n, n) if n else (float("nan"), float("nan"), 0)

    out = {}
    rng = random.Random(1)
    boots = [[js[rng.randrange(len(js))] for _ in js] for _ in range(n_boot)]
    for cls in ("dead", "hard", "easy"):
        ch, rr, n = stat(js, cls)
        if not n:
            continue
        ds_ = sorted(100 * (s[0] - s[1]) for s in (stat(b, cls) for b in boots) if s[2])
        out[cls] = {"failed_rows": n, "child_repair_pct": round(100 * ch, 2), "rerun_flip_pct": round(100 * rr, 2),
                    "d_pp": round(100 * (ch - rr), 2),
                    "d_ci95": [round(ds_[int(0.025 * len(ds_))], 2),
                               round(ds_[int(0.975 * len(ds_)) - 1], 2)]}  # fmt: skip
    out["proposals_paired"] = len(js)
    return out


def report(ds: str, r: dict) -> str:
    s = (f"{ds}: proposals {r['proposals']} completed {r['completed']} skipped {r['skipped']}  repair "
         f"{json.dumps(r['repair'])}  ratio hard/dead {r['ratio_hard_over_dead']} CI {r['ratio_ci95']}  "
         f"accepted {r['accepted']}")  # fmt: skip
    if "null" in r:
        s += f"\n{ds}: paired null (child repair - parent re-read flip) {json.dumps(r['null'])}"
    return s


def analyze(cfg: dict, results: dict) -> dict:
    """Fixed decision rule (docs/SCREENS.md, P1; N2 when the rule has kind "null")."""
    rule = cfg["repair"]["rule"]
    if rule.get("kind") == "null":
        return analyze_null(cfg, results, rule)
    per, ok, drop = {}, True, False
    for ds in cfg["datasets"]:
        r = results.get(ds)
        if not r or "error" in r:
            per[ds] = {"error": "missing"}
            ok = False
            continue
        d = r["repair"]["dead"]["rate_pct"] / 100
        h = r["repair"]["hard"]["rate_pct"] / 100
        lo = r["ratio_ci95"][0]
        checks = {
            "ratio_ge_2": d == 0 and h > 0 or (d > 0 and h / d >= rule["ratio"]),
            "ratio_ci_above_1": lo > 1.0,
            "dead_le_10pct": d <= rule["dead_max"],
        }
        ok &= all(checks.values())
        drop |= d > rule["dead_drop"]
        per[ds] = {"checks": checks, "dead_pct": round(100 * d, 2), "hard_pct": round(100 * h, 2),
                   "ratio_ci95": r["ratio_ci95"]}  # fmt: skip
    verdict = "SUPPORTED" if ok else ("DROP PROPOSER CONSUMER" if drop else "NOT SUPPORTED")
    return {"per_dataset": per, "verdict": verdict}


def analyze_null(cfg: dict, results: dict, rule: dict) -> dict:
    """N2 rule (docs/SCREENS.md, N2): REPAIR iff on every task d(hard) >= min_d_pp, its lower bound > 0, and
    d(hard) >= ratio x d(dead); otherwise FLIP PREDICTION. NO ANSWER if a task is missing."""
    per, ok = {}, True
    for ds in cfg["datasets"]:
        r = results.get(ds)
        if not r or "error" in r or "null" not in r or "hard" not in r["null"] or "dead" not in r["null"]:
            return {"per_dataset": per, "verdict": "NO ANSWER", "missing": ds}
        h, d = r["null"]["hard"], r["null"]["dead"]
        checks = {
            "d_hard_ge_min": h["d_pp"] >= rule["min_d_pp"],
            "d_hard_lb_gt_0": h["d_ci95"][0] > 0,
            "d_hard_ge_ratio_x_d_dead": h["d_pp"] >= rule["ratio"] * d["d_pp"],
        }
        ok &= all(checks.values())
        per[ds] = {"checks": checks, "d_hard_pp": h["d_pp"], "d_hard_ci95": h["d_ci95"], "d_dead_pp": d["d_pp"],
                   "rerun_flip_hard_pct": h["rerun_flip_pct"], "rerun_flip_dead_pct": d["rerun_flip_pct"]}  # fmt: skip
    return {"per_dataset": per, "verdict": "REPAIR" if ok else "FLIP PREDICTION"}
