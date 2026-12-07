"""E4: is the gain anatomy about GEPA or about reflective prompt optimizers? (docs/SCREENS.md E4)

S1 re-read GEPA's saved programs on the PARETO rows of eight RIDER tasks. The seed-0 MIPROv2 and SIMBA programs of the
same tasks were saved by RIDER-4D's competitor runs (the PeachTrees cells' `rigid_from`: a dspy program state,
instructions + demos, sha256-checked). This node reads each of them `best_reads` times on S1's rows, in S1's task
setup (S1's contracts, GLM 5.3 Flash on wafer/us through the proxy, cache off, pass = score >= 1.0), and reuses S1's
six seed reads of each row (joined by uid) for the anatomy. One fresh seed read per row (`seed_reads`) measures drift
of the seed since S1 (`glitchmap.fate.drift`, |z| > 3 flagged; reported, it does not change the verdict).

Per optimizer, pooled over (task, row), S1's rule with the held-out estimator (fixed before the run, SCREENS E4):
  NO ANSWER    fewer than 4 tasks with net gain > 0, or the pooled net gain's lower bound <= 0
  GENERAL      held-out flaky share lower bound > 40 % and re-read share lower bound > 20 %
  NOT GENERAL  flaky share upper bound < 40 %
  MIXED        otherwise
Paper level:
  PROMPT-OPTIMIZERS  neither MIPROv2 nor SIMBA is NOT GENERAL, and both have an answer (not NO ANSWER)
  GEPA-ONLY          either is NOT GENERAL
  UNDETERMINED       otherwise (an optimizer with no pooled gain has no anatomy to compare)
Reported beside: GEPA's S1 numbers under the same estimator, and the re-read as rates per optimizer.

Called by ps.py when node.json has "mode": "optreread"; one subprocess per dataset (BFCL, LCB in their own venvs).
"""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rereadpanel import _state, load_reads, log


def load_saved(bench, spec: dict):
    """A saved dspy program state (instructions + demos) loaded into a fresh program of the task, as RIDER's worker
    v83 builds the PeachTrees cells' rigid form."""
    data = Path(spec["path"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == spec["sha256"], f"program file {spec['path']}"
    p = bench.make_program()()
    try:
        p.load(spec["path"], allow_pickle=True)
    except TypeError:
        p.load(spec["path"])
    return p


def run_one(cfg: dict, tag: str, ds: str, out_root: Path) -> dict:
    import xm

    from glitchmap.anatomy import gain_anatomy, reread_share
    from glitchmap.fate import drift

    c = cfg["optreread"]
    spec = c["tasks"][ds]
    ps_ = c["pass_score"]
    out = out_root / ds
    out.mkdir(parents=True, exist_ok=False)
    xm.CONTRACTS[ds] = spec["contract"]
    fsw, dspy, bench, roles = xm.setup(ds)
    dspy.configure(lm=xm.make_lm(dspy, f"{tag}-{ds}-task"))
    rows = roles["PARETO"]
    n = min(len(rows), c.get("limit") or len(rows))
    uids = [r.get("_uid") for r in rows[:n]]

    cands, _, _ = _state(spec["seed_state"])
    base = bench.make_program()()
    seed_prog = base.deepcopy()
    for name, pred in seed_prog.named_predictors():
        if name in cands[0]:
            pred.signature = pred.signature.with_instructions(cands[0][name])
    progs = {"seed": seed_prog} | {opt: load_saved(bench, sp) for opt, sp in spec["programs"].items()}
    seed_instr = {name: pr.signature.instructions for name, pr in seed_prog.named_predictors()}
    for opt, p in progs.items():
        demos = sum(len(getattr(pr, "demos", []) or []) for _, pr in p.named_predictors())
        changed = sum(pr.signature.instructions != seed_instr.get(name) for name, pr in p.named_predictors())
        log(f"{ds}: program {opt}: {len(p.named_predictors())} predictors, {demos} demos, {changed} instructions "
            f"differ from the seed")  # fmt: skip
        if opt != "seed":
            assert demos or changed, f"{ds}: {opt}'s saved program loaded as the seed (no demo, no new instruction)"
    jobs = [("seed", r, i) for r in range(c["seed_reads"]) for i in range(n)]
    jobs += [(opt, r, i) for opt in spec["programs"] for r in range(c["best_reads"]) for i in range(n)]

    def one(job):
        name, _, i = job
        ex = bench.example(rows[i])
        pred, _ = xm.run_capture(dspy, progs[name], ex)
        try:
            return float(bench.score(ex, pred))
        except Exception:  # noqa: BLE001 - an unscorable prediction scores 0, as GEPA's failure_score
            return 0.0

    t0 = time.time()
    threads = c["threads"].get(ds, 2) if isinstance(c["threads"], dict) else c["threads"]
    with ThreadPoolExecutor(threads) as pool:
        scores = list(pool.map(one, jobs))
    log(f"{ds}: {len(jobs)} reads in {time.time() - t0:.0f}s")
    fresh: dict[str, dict[int, list[float]]] = {name: {i: [] for i in range(n)} for name in progs}
    with open(out / "reads.jsonl", "w", encoding="utf-8") as fh:
        for (name, r, i), s in zip(jobs, scores, strict=True):
            fresh[name][i].append(s)
            fh.write(json.dumps({"prog": name, "read": r, "row": i, "uid": uids[i], "score": s}) + "\n")

    s1 = _s1_seed(c["s1_reads"], ds)
    missing = [u for u in uids if u not in s1]
    assert not missing, f"{ds}: {len(missing)} rows have no S1 seed reads (e.g. {missing[:2]})"
    seed = {i: s1[uids[i]] for i in range(n)}
    res = {"ds": ds, "rows": n, "contract": spec["contract"], "programs": spec["programs"],
           "drift_seed": drift(seed, fresh["seed"], pass_score=ps_), "per_optimizer": {}}  # fmt: skip
    for opt in spec["programs"]:
        res["per_optimizer"][opt] = {
            "anatomy": gain_anatomy(seed, fresh[opt], pass_score=ps_, min_seed=3, holdout=True, n_boot=c["n_boot"],
                                    rng_seed=cfg["seed"]),
            "reread": reread_share(seed, fresh[opt], pass_score=ps_, paired=False, n_boot=c["n_boot"],
                                   rng_seed=cfg["seed"]),
            "mean_score": sum(sum(v) for v in fresh[opt].values()) / sum(len(v) for v in fresh[opt].values()),
        }  # fmt: skip
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    print(report(ds, res), flush=True)
    return res


def _s1_seed(root: str, ds: str) -> dict[str, list[float]]:
    out: dict[str, list[tuple[int, float]]] = {}
    for x in Path(root, ds, "reads.jsonl").read_text(encoding="utf-8").splitlines():
        o = json.loads(x)
        if o["prog"] == "seed":
            out.setdefault(o["uid"], []).append((o["read"], o["score"]))
    return {u: [s for _, s in sorted(v)] for u, v in out.items()}


def _f(x, p=".3f"):
    return "nan" if x is None or x != x else format(x, p)


def report(ds: str, r: dict) -> str:
    d = r["drift_seed"]
    lines = [f"{ds}: {r['rows']} rows; seed drift since S1 {_f(d.get('saved_mean'))} -> {_f(d.get('fresh_mean'))} "
             f"z {_f(d.get('z'), '+.1f')}{' FLAGGED' if d.get('flagged') else ''}"]  # fmt: skip
    for opt, o in r["per_optimizer"].items():
        a, rr = o["anatomy"], o["reread"]
        if not a.get("items"):
            lines.append(f"  {opt}: no items")
            continue
        b = a["bins"]
        lines.append(
            f"  {opt}: seed {_f(a['seed_mean'])} -> {_f(a['best_mean'])} net {_f(a['net_gain'], '+.3f')} "
            f"[{_f(a['net_gain_ci'][0], '+.3f')}, {_f(a['net_gain_ci'][1], '+.3f')}]; gain share never/flaky/always "
            f"{_f(b['never']['gain_share'], '.2f')}/{_f(b['flaky']['gain_share'], '.2f')}/"
            f"{_f(b['always']['gain_share'], '.2f')}; re-read share {_f(rr['reread_share'], '.2f')}"
        )
    return "\n".join(lines)


def decide_opt(seed: dict, best: dict, c: dict, rng_seed: int = 0) -> dict:
    """S1's pooled rule, held-out estimator (rereadpanel.decide with holdout=True)."""
    from rereadpanel import decide

    return decide(seed, best, {**c, "holdout": True}, rng_seed)


def paper_verdict(per_opt: dict[str, str]) -> str:
    vs = list(per_opt.values())
    if any(v == "NOT GENERAL" for v in vs):
        return "GEPA-ONLY"
    if all(v in ("GENERAL", "MIXED") for v in vs):
        return "PROMPT-OPTIMIZERS"
    return "UNDETERMINED"


def analyze(cfg: dict, results: dict) -> dict:
    from glitchmap.anatomy import reread_share

    c = cfg["optreread"]
    ps_ = c["pass_score"]
    opts = sorted({o for ds in cfg["datasets"] for o in c["tasks"][ds]["programs"]})
    out: dict = {"per_dataset": {}, "per_optimizer": {}}
    pooled = {o: ({}, {}) for o in opts}
    for ds in cfg["datasets"]:
        r = results.get(ds)
        if not r or "error" in r:
            out["per_dataset"][ds] = {"answer": False, "why": (r or {}).get("error", "missing")}
            continue
        s1 = _s1_seed(c["s1_reads"], ds)
        gains = {o: v["anatomy"].get("net_gain") for o, v in r["per_optimizer"].items()}
        out["per_dataset"][ds] = {"answer": True, "drift_z": r["drift_seed"].get("z"),
                                  "drift_flagged": r["drift_seed"].get("flagged"), "net_gain": gains}  # fmt: skip
        reads: dict = {}
        for x in Path(f"runs/optreread/{ds}/reads.jsonl").read_text(encoding="utf-8").splitlines():
            o = json.loads(x)
            reads.setdefault((o["prog"], o["uid"]), []).append(o["score"])
        for opt in r["per_optimizer"]:
            for (prog, uid), v in reads.items():
                if prog == opt:
                    pooled[opt][0][(ds, uid)] = s1[uid]
                    pooled[opt][1][(ds, uid)] = v
    for opt in opts:
        seed, best = pooled[opt]
        pos = sum(1 for d in out["per_dataset"].values() if d.get("answer") and (d["net_gain"].get(opt) or 0) > 0)
        v = {"verdict": "NO ANSWER", "tasks_positive": pos} if pos < c["min_tasks"] or not seed else {
            "tasks_positive": pos, **decide_opt(seed, best, c, cfg["seed"])}  # fmt: skip
        if seed:
            rr = reread_share(seed, best, pass_score=ps_, paired=False, n_boot=1)
            v["rates"] = {"apparent": rr["best_solves"], "reread": rr["reread_solves"],
                          "excess": rr["best_solves"] - rr["reread_solves"]}  # fmt: skip
        out["per_optimizer"][opt] = v
    g_s, g_b = load_reads(c["s1_reads"], [ds for ds in cfg["datasets"] if out["per_dataset"][ds].get("answer")])
    if g_s:
        out["gepa_s1_heldout"] = decide_opt(g_s, g_b, c, cfg["seed"])
    out["verdict"] = paper_verdict({o: out["per_optimizer"][o]["verdict"] for o in opts})
    return out
