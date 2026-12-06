"""S1: is "the optimizer mostly stabilizes what the seed could do sometimes" general, or a QA-task accident?

Fable's D1 (docs/GLITCHMAP-NEXT-FABLE-20261205.md, section 3) found on HotpotQA, HoVer and IFBench that 61-71 % of a
GEPA gain sits on rows the seed program solves only sometimes, and that a plain re-read of the seed also produces
35-58 % of the optimizer's apparent fixes. This node re-reads saved programs on nine other RIDER tasks:

  programs  per task two saved GLM GEPA runs (docs/fable-20261204/data, fixed in node.json): the seed program
            (candidate 0) and each run's best candidate (argmax of its saved PARETO mean, as GEPA picks it)
  reads     every PARETO row: the seed `seed_reads` times, each run's best `best_reads` times; fresh calls, cache off,
            GLM 5.3 Flash through the proxy (wafer/us); pass = score >= pass_score (1.0, full credit)
  stats     glitchmap.anatomy.gain_anatomy / reread_share on (seed reads, the best reads of both runs) per task and
            pooled over (task, row); glitchmap.fate.drift of the fresh seed against the saved seed rows (the saved
            runs were served by open-inference fp4 / coreweave fp8); alignment = per-row correlation of the fresh seed
            pass rate with the saved one (< 0.3: the task has NO ANSWER, the row order would not be the saved one)

Decision rule (fixed before the run, docs/SCREENS.md S1), pooled over (task, row) of every aligned task (no selection
on the sign of a task's gain: selecting positive tasks makes an A/A panel look like stabilization):
  NO ANSWER    fewer than 4 aligned tasks with net gain > 0, or the pooled net gain's lower bound <= 0
  GENERAL      flaky (stabilization) share lower bound > 40 % and re-read share lower bound > 20 %
  NOT GENERAL  flaky share upper bound < 40 %
  MIXED        otherwise
  DRIFT is flagged per task (|z| > 3) and reported; it does not change the verdict (both arms are read fresh).

E3 (docs/SCREENS.md E3) reuses this module out of sample: "role": "DEV" reads the same saved programs on DEV rows,
which neither GEPA run selected on ("rows_n" per task); "holdout": true uses the held-out estimator from the start;
"insample_reads" points at S1's reads, so the in-sample gain, the shrinkage and an S1 + E3 pooled anatomy are reported
beside the verdict. Alignment and drift need saved per-row scores, which exist only on PARETO: out of sample a task
answers iff its fresh seed reads are not all zero (an all-zero task is an infrastructure failure, as S1's PUPA). The
defaults keep S1 exactly as it ran (PARETO, holdout False, no extras).

Called by ps.py when node.json has "mode": "reread"; one subprocess per dataset (BFCL in its own venv).
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _state(path: str):
    st = pickle.load(open(path, "rb"))  # noqa: S301 - our own saved GEPA states
    cands = st["program_candidates"]
    subs = [[float(s[k]) for k in sorted(s)] if isinstance(s, dict) else [float(x) for x in s]
            for s in st["prog_candidate_val_subscores"]]  # fmt: skip
    means = [sum(s) / len(s) for s in subs]
    best = max(range(len(means)), key=lambda k: (means[k], -k))  # first of the ties, as GEPA's argmax
    return cands, subs, best


def _corr(a: list[float], b: list[float]) -> float:
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if not va or not vb:
        return float("nan")
    return sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True)) / (va * vb) ** 0.5


def run_one(cfg: dict, tag: str, ds: str, out_root: Path) -> dict:
    import xm  # experiments/xm on sys.path (ps.py puts it there)

    from glitchmap.anatomy import gain_anatomy, reread_share
    from glitchmap.fate import drift

    c = cfg["reread"]
    spec = c["tasks"][ds]
    ps_ = c["pass_score"]
    out = out_root / ds
    out.mkdir(parents=True, exist_ok=False)
    xm.CONTRACTS[ds] = spec["contract"]
    fsw, dspy, bench, roles = xm.setup(ds)
    dspy.configure(lm=xm.make_lm(dspy, f"{tag}-{ds}-task"))
    role = c.get("role", "PARETO")
    in_sample = role == "PARETO"
    rows = roles[role]
    n = min(len(rows), (c.get("rows_n") or {}).get(ds) or c.get("limit") or len(rows))

    runs = [_state(p) for p in spec["states"]]
    for cands, subs, _ in runs:
        assert len(subs[0]) == len(roles["PARETO"]), f"{ds}: saved val set {len(subs[0])} rows, PARETO {len(rows)}"
    if not in_sample:
        par = {r.get("_uid") for r in roles["PARETO"]} | {r.get("_uid") for r in roles.get("FIT", [])}
        assert not par & {r.get("_uid") for r in rows[:n]}, f"{ds}: {role} rows overlap FIT / PARETO"
    if any(r[0][0] != runs[0][0][0] for r in runs):
        log(f"{ds}: WARNING the runs' seed candidates differ; run 0's seed is read")
    base = bench.make_program()()

    def build(cand: dict):
        p = base.deepcopy()
        for name, pred in p.named_predictors():
            if name in cand:
                pred.signature = pred.signature.with_instructions(cand[name])
        return p

    progs = {"seed": build(runs[0][0][0])}
    for k, (cands, _, b) in enumerate(runs):
        progs[f"best{k}"] = build(cands[b])
    jobs = [("seed", r, i) for r in range(c["seed_reads"]) for i in range(n)]
    jobs += [(f"best{k}", r, i) for k in range(len(runs)) for r in range(c["best_reads"]) for i in range(n)]

    def one(job):
        name, r, i = job
        ex = bench.example(rows[i])
        pred, _ = xm.run_capture(dspy, progs[name], ex)
        try:
            s = float(bench.score(ex, pred))
        except Exception:  # noqa: BLE001 - an unscorable prediction scores 0, as GEPA's failure_score
            s = 0.0
        return s

    t0 = time.time()
    threads = c["threads"].get(ds, 2) if isinstance(c["threads"], dict) else c["threads"]
    with ThreadPoolExecutor(threads) as pool:
        scores = list(pool.map(one, jobs))
    log(f"{ds}: {len(jobs)} reads in {time.time() - t0:.0f}s")
    seed: dict[int, list[float]] = {i: [] for i in range(n)}
    best: dict[int, list[float]] = {i: [] for i in range(n)}
    with open(out / "reads.jsonl", "w", encoding="utf-8") as fh:
        for (name, r, i), s in zip(jobs, scores, strict=True):
            (seed if name == "seed" else best)[i].append(s)
            fh.write(json.dumps({"prog": name, "read": r, "row": i, "uid": rows[i].get("_uid"), "score": s}) + "\n")

    res = {
        "ds": ds, "role": role, "rows": n, "contract": spec["contract"], "states": spec["states"],
        "best_index": [r[2] for r in runs], "candidates": [len(r[0]) for r in runs],
        # holdout False as S1 ran (same reads bin and measure); E3 sets it True (docs/round-r-data/s1_split_half.py)
        "anatomy": gain_anatomy(seed, best, pass_score=ps_, min_seed=3, holdout=c.get("holdout", False),
                                n_boot=c["n_boot"], rng_seed=cfg["seed"]),
        "reread": reread_share(seed, best, pass_score=ps_, paired=False, n_boot=c["n_boot"], rng_seed=cfg["seed"]),
        "mean_score": {"seed": sum(sum(v) for v in seed.values()) / sum(len(v) for v in seed.values()),
                       "best": sum(sum(v) for v in best.values()) / sum(len(v) for v in best.values())},
        "saved_best_mean": [sum(run[1][run[2]]) / len(run[1][run[2]]) for run in runs],
        "alignment": None, "drift_seed": {}, "drift_best": {},
    }  # fmt: skip
    if in_sample:
        saved_seed = {i: [run[1][0][i] for run in runs] for i in range(n)}
        saved_best = {i: [run[1][run[2]][i] for run in runs] for i in range(n)}
        rate = [sum(x >= ps_ for x in v) / len(v) for v in (seed[i] for i in range(n))]
        srate = [sum(x >= ps_ for x in v) / len(v) for v in (saved_seed[i] for i in range(n))]
        res["alignment"] = _corr(rate, srate)
        res["drift_seed"] = drift(saved_seed, seed, pass_score=ps_)
        res["drift_best"] = drift(saved_best, best, pass_score=ps_)
        res["saved_best_mean"] = [sum(run[1][run[2]][:n]) / n for run in runs]
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    print(report(ds, res), flush=True)
    return res


def _f(x, p=".3f"):
    return "nan" if x is None or x != x else format(x, p)


def report(ds: str, r: dict) -> str:
    a, rr, d = r["anatomy"], r["reread"], r["drift_seed"]
    if not a.get("items"):
        return f"{ds}: no items"
    b = a["bins"]
    return (f"{ds}: {r['rows']} rows, alignment {_f(r['alignment'], '.2f')}, best idx {r['best_index']}\n"
            f"  pass seed {_f(a['seed_mean'])} best {_f(a['best_mean'])} net {_f(a['net_gain'], '+.3f')} "
            f"[{_f(a['net_gain_ci'][0], '+.3f')}, {_f(a['net_gain_ci'][1], '+.3f')}]  (saved best "
            f"{[round(x, 3) for x in r['saved_best_mean']]})\n"
            f"  rows never/flaky/always {b['never']['rows']}/{b['flaky']['rows']}/{b['always']['rows']}  gain share "
            f"{_f(b['never']['gain_share'], '.2f')}/{_f(b['flaky']['gain_share'], '.2f')}/"
            f"{_f(b['always']['gain_share'], '.2f')}  flaky CI [{_f(a['flaky_share_ci'][0], '.2f')}, "
            f"{_f(a['flaky_share_ci'][1], '.2f')}]\n"
            f"  re-read share {_f(rr['reread_share'], '.2f')} [{_f(rr['reread_share_ci'][0], '.2f')}, "
            f"{_f(rr['reread_share_ci'][1], '.2f')}]  seed majority-5 {_f(a['seed_majority_5'])}\n"
            f"  drift seed {_f(d.get('saved_mean'))} -> {_f(d.get('fresh_mean'))} z {_f(d.get('z'), '+.1f')}"
            f"{' FLAGGED' if d.get('flagged') else ''}, revived dead {len(d.get('revived_dead', []))}")  # fmt: skip


def analyze(cfg: dict, results: dict) -> dict:
    """Fixed decision rule (docs/SCREENS.md, S1)."""
    c = cfg["reread"]
    per, seed, best = {}, {}, {}
    for ds in cfg["datasets"]:
        r = results.get(ds)
        if not r or "error" in r:
            per[ds] = {"answer": False, "why": (r or {}).get("error", "missing")}
            continue
        al = r["alignment"]
        g = r["anatomy"].get("net_gain", float("nan"))
        if c.get("role", "PARETO") == "PARETO":
            ok = al == al and al >= c["min_alignment"]
        else:  # no saved per-row scores out of sample: an all-zero seed is an infrastructure failure
            ok = r["mean_score"]["seed"] > 0
        per[ds] = {"answer": ok, "alignment": al, "net_gain": g, "positive": ok and g > 0,
                   "drift_flagged": r["drift_seed"].get("flagged"), "drift_z": r["drift_seed"].get("z")}  # fmt: skip
        if ok:
            for x in Path(f"runs/reread/{ds}/reads.jsonl").read_text(encoding="utf-8").splitlines():
                o = json.loads(x)
                (seed if o["prog"] == "seed" else best).setdefault((ds, o["row"]), []).append(o["score"])
    k = sum(v.get("positive", False) for v in per.values())
    if k < c["min_tasks"] or not seed:
        out = {"per_dataset": per, "tasks_positive": k, "verdict": "NO ANSWER"}
    else:
        v = decide(seed, best, c, cfg["seed"])
        out = {"per_dataset": per, "tasks_positive": k, "tasks_pooled": sum(x["answer"] for x in per.values()), **v}
    if c.get("insample_reads") and seed:  # reported whatever the verdict: the shrinkage matters most under NO ANSWER
        ins_s, ins_b = load_reads(c["insample_reads"], [ds for ds in per if per[ds]["answer"]])
        out["reported"] = extras(seed, best, ins_s, ins_b, c, cfg["seed"])
    return out


def load_reads(root: str, datasets: list[str]) -> tuple[dict, dict]:
    """S1's reads.jsonl per dataset -> (seed, best) keyed by (ds, row)."""
    seed: dict = {}
    best: dict = {}
    for ds in datasets:
        for x in Path(root, ds, "reads.jsonl").read_text(encoding="utf-8").splitlines():
            o = json.loads(x)
            (seed if o["prog"] == "seed" else best).setdefault((ds, o["row"]), []).append(o["score"])
    return seed, best


def _gain_items(seed: dict, best: dict, ps_: float) -> list[float]:
    return [sum(x >= ps_ for x in best[k]) / len(best[k]) - sum(x >= ps_ for x in seed[k]) / len(seed[k])
            for k in seed if k in best and seed[k] and best[k]]  # fmt: skip


def _boot_mean(xs: list[float], n_boot: int, rng) -> list[float]:
    m = [sum(xs[rng.randrange(len(xs))] for _ in xs) / len(xs) for _ in range(n_boot)]
    m.sort()
    return m


def extras(seed: dict, best: dict, ins_seed: dict, ins_best: dict, c: dict, rng_seed: int = 0) -> dict:
    """E3's reported numbers beside the verdict (docs/SCREENS.md E3): the in-sample gain on S1's fresh reads of the
    same programs, the shrinkage (in-sample minus out-of-sample, independent row bootstraps), the re-read as rates
    out of sample, and the held-out anatomy pooled over S1's and E3's rows."""
    import random

    from glitchmap.anatomy import gain_anatomy, reread_share

    ps_ = c["pass_score"]
    nb = c["n_boot"]
    rng = random.Random(rng_seed)
    out_g, in_g = _gain_items(seed, best, ps_), _gain_items(ins_seed, ins_best, ps_)
    bo, bi = _boot_mean(out_g, nb, rng), _boot_mean(in_g, nb, rng)
    rng.shuffle(bi)
    sh = sorted(i - o for i, o in zip(bi, bo, strict=True))
    q = lambda xs: [xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs)) - 1]]  # noqa: E731
    rr = reread_share(seed, best, pass_score=ps_, paired=False, n_boot=1)
    keys = list(seed)
    diffs = []
    for _ in range(nb):
        ks = [keys[rng.randrange(len(keys))] for _ in keys]
        r = reread_share({i: seed[k] for i, k in enumerate(ks)}, {i: best[k] for i, k in enumerate(ks)},
                         pass_score=ps_, paired=False, n_boot=1)  # fmt: skip
        diffs.append(r["best_solves"] - r["reread_solves"])
    diffs.sort()
    ps = {("e3",) + k: v for k, v in seed.items()} | {("s1",) + k: v for k, v in ins_seed.items()}
    pb = {("e3",) + k: v for k, v in best.items()} | {("s1",) + k: v for k, v in ins_best.items()}
    pa = gain_anatomy(ps, pb, pass_score=ps_, min_seed=3, holdout=True, n_boot=nb, rng_seed=rng_seed)
    ia = gain_anatomy(ins_seed, ins_best, pass_score=ps_, min_seed=3, holdout=True, n_boot=nb, rng_seed=rng_seed)
    return {
        "out_gain": sum(out_g) / len(out_g), "out_gain_ci": q(bo), "out_rows": len(out_g),
        "in_gain": sum(in_g) / len(in_g), "in_gain_ci": q(sorted(bi)), "in_rows": len(in_g),
        "shrinkage": sum(in_g) / len(in_g) - sum(out_g) / len(out_g), "shrinkage_ci": q(sh),
        "rates_out": {"apparent": rr["best_solves"], "reread": rr["reread_solves"],
                      "excess": rr["best_solves"] - rr["reread_solves"], "excess_ci": q(diffs),
                      "ratio": rr["reread_share"]},
        "insample_heldout_flaky_share": ia["flaky_share"], "insample_heldout_flaky_share_ci": ia["flaky_share_ci"],
        "pooled_heldout_flaky_share": pa["flaky_share"], "pooled_heldout_flaky_share_ci": pa["flaky_share_ci"],
        "pooled_rows": pa["items"],
    }  # fmt: skip


def decide(seed: dict, best: dict, c: dict, rng_seed: int = 0) -> dict:
    """The pooled part of the rule; also what docs/round-r-data/s1_rule_power.py simulates."""
    from glitchmap.anatomy import gain_anatomy, reread_share

    ps_ = c["pass_score"]
    # holdout False as S1 ran; E3 sets it True (the regression-free split: docs/round-r-data/s1_split_half.py)
    a = gain_anatomy(
        seed, best, pass_score=ps_, min_seed=3, holdout=c.get("holdout", False), n_boot=c["n_boot"], rng_seed=rng_seed
    )
    rr = reread_share(seed, best, pass_score=ps_, paired=False, n_boot=c["n_boot"], rng_seed=rng_seed)
    fl, rs = a["flaky_share_ci"], rr["reread_share_ci"]
    if not a["net_gain_ci"][0] > 0:
        v = "NO ANSWER"
    elif fl[0] > c["flaky_lb"] and rs[0] > c["reread_lb"]:
        v = "GENERAL"
    elif fl[1] < c["flaky_lb"]:
        v = "NOT GENERAL"
    else:
        v = "MIXED"
    return {"pooled_items": a["items"], "net_gain": a["net_gain"],
            "net_gain_ci": a["net_gain_ci"], "flaky_share": a["flaky_share"], "flaky_share_ci": fl,
            "flaky_rows": a["bins"]["flaky"]["row_share"], "reread_share": rr["reread_share"], "reread_share_ci": rs,
            "seed_majority_5": a["seed_majority_5"], "seed_mean": a["seed_mean"], "verdict": v}  # fmt: skip


if __name__ == "__main__":
    print("run through ps.py (mode reread)", file=sys.stderr)
