"""N3: does N1 hold on tool-using tasks, where AdaMAST was built to work?

Per task (ToolHop: ReAct over tools; BFCL multi-turn: function calls against stateful APIs), all stock, GLM 5.3 Flash
(wafer/us, through the proxy) for every role:
  harvest   the task's base program (the seed program of RIDER's saved GEPA runs) on every PARETO row, `reads`
            times, traces captured and segmented as xm's harvest does (segment_dspy_batch + failure_taxonomy's
            harvest_traces / write_generation_traces)
  taxonomy  stock AdaMAST generation on those traces (experiments/xm/adamast_gen.py: generate_taxonomy, 5 rounds,
            kappa 0.75, coverage 0.70), its own venv; whatever status the gate returns is used and reported
  codes     the GEPA team's stock judge (failure_taxonomy.LLMFailureJudge, score-blind) on every trace, twice
  fate      RIDER's saved GLM GEPA runs of the task (docs/fable-20261204/data/gepa_matrices.json.gz, as the review's
            x7c): unit = (row, run) where the run's seed program fails the row; outcome = the run's best program
            solves it; class rate = solve rate over the candidates of the OTHER runs (leave-one-run-out)
  AdaMAST   per row: the mean number of distinct codes over its base rollouts (read 1); more codes = less fixable
Alignment check (fixed before the run): the per-row correlation between the base pass rate here and the mean seed
score of the saved runs must be >= 0.3, else the task is NO ANSWER (the saved runs' row order would not be PARETO's).
Base traces use the proxy's GLM settings (the saved runs used open-inference fp4 with reasoning effort low); the
fate data come from the saved runs only.

Decision rule (fixed before the run, docs/SCREENS.md N3), pooled over the tasks with an answer, bootstrap over rows:
  HOLDS         AUC(class rate) >= 0.75 with a lower bound > 0.65, and AUC(class rate) - AUC(AdaMAST) lower bound > 0
  KILL          AUC(class rate) < 0.70 (GLITCHMAP freezes at 2.1)
  INCONCLUSIVE  otherwise

E7 (docs/SCREENS.md E7; R5 of docs/GLITCHMAP-NEXT-FABLE-20261205.md) reuses it at adequate n: BIRD, LCB, GPQA,
NatPlan harvested and judged here as N3 did; ToolHop and BFCL from N3's saved judgments ("reuse": {ds: path}, no
model call); fate pairs carry a fifth field, "matched" (the fresh base fails the row >= matched_min_fails times);
"rule": {"kind": "r5"} applies analyze_r5.

Called by ps.py when node.json has "mode": "fatetools"; one subprocess per dataset (BFCL in its own venv).
"""

from __future__ import annotations

import gzip
import json
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from fatejudge import auc, kappa, q  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def run_one(cfg: dict, tag: str, ds: str, out_root: Path) -> dict:
    import xm  # experiments/xm on sys.path (ps.py puts it there)
    from failure_taxonomy import LLMFailureJudge, harvest_traces, load_taxonomy, write_generation_traces

    from glitchmap.integrations.gepa import segment_dspy_batch

    c = cfg["fatetools"]
    out = out_root / ds
    out.mkdir(parents=True, exist_ok=False)
    if ds in c.get("reuse", {}):  # E7: N3's saved judgments of this task (same stock protocol), no model call
        src = c["reuse"][ds]
        recs = [json.loads(x) for x in (REPO / src).read_text(encoding="utf-8").splitlines() if x.strip()]
        n = 1 + max(r["row"] for r in recs)
        res = stats(cfg, ds, recs, n) | {"ds": ds, "rows": n, "reused": src}
        (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
        print(report(ds, res), flush=True)
        return res
    xm.CONTRACTS[ds] = c["contracts"][ds]
    fsw, dspy, bench, roles = xm.setup(ds)
    dspy.configure(lm=xm.make_lm(dspy, f"{tag}-{ds}-task"))
    rows = roles["PARETO"][: c.get("limit") or None]  # limit: smoke only (no saved run then matches n)
    n = len(rows)
    program = bench.make_program()()
    names = xm.names_map(bench)

    # 1. harvest: every row `reads` times; order (read, row)
    jobs = [(r, i) for r in range(c["reads"]) for i in range(n)]

    def one(job):
        r, i = job
        ex = bench.example(rows[i])
        pred, trace = xm.run_capture(dspy, program, ex)
        try:
            s = float(bench.score(ex, pred))
        except Exception:
            s = 0.0
        return ex, pred, trace, s

    t0 = time.time()
    with ThreadPoolExecutor(c["threads"]) as pool:
        res = list(pool.map(one, jobs))
    batch = SimpleNamespace(trajectories=[{"example": ex, "prediction": p, "trace": t} for ex, p, t, _ in res],
                            scores=[s for *_, s in res])  # fmt: skip
    seg = segment_dspy_batch(batch, names)
    # explicit ids: harvest_traces would key by the example's own id, which repeats across reads
    ids = [f"{rows[i].get('_uid', i)}#r{r}" for r, i in jobs]
    traces = harvest_traces(seg, instance_ids=ids, tasks=[r["inputs"] for r in seg.trajectories])
    write_generation_traces(traces, out / "adamast-traces.jsonl")
    scores = [s for *_, s in res]
    pr = sum(s >= 1 for s in scores) / len(scores)
    log(f"{ds}: harvest {len(res)} rollouts in {time.time() - t0:.0f}s, pass rate {pr:.3f}")

    # 2. stock AdaMAST taxonomy on these traces
    tdir = out / "adamast"
    env = dict(os.environ, OPENAI_BASE_URL=f"{xm.PROXY}/t/{tag}-{ds}-adamast-gen/v1", OPENAI_API_KEY="proxy",
               PYTHONUTF8="1")  # fmt: skip
    cmd = [c["adamast_python"], str(REPO / "experiments" / "xm" / "adamast_gen.py"), str(out / "adamast-traces.jsonl"),
           str(tdir), xm.STRONG]  # fmt: skip
    t0 = time.time()
    rc = subprocess.run(cmd, env=env).returncode
    log(f"{ds}: adamast generation exit {rc} in {time.time() - t0:.0f}s")
    manifest = (
        json.loads((tdir / "manifest.json").read_text(encoding="utf-8")) if (tdir / "manifest.json").exists() else {}
    )
    tax = load_taxonomy(tdir / "taxonomy.json")

    # 3. the stock judge, twice
    judge_lm = xm.make_lm(dspy, f"{tag}-{ds}-judge", model=xm.STRONG)

    def judge_text(prompt: str) -> str:
        o = judge_lm(prompt)[0]
        return o["text"] if isinstance(o, dict) else o

    reads = []
    for k in range(c["judge_reads"]):
        j = LLMFailureJudge(taxonomy=tax, lm=judge_text, max_workers=c["threads"], log=log)
        reads.append(j.judge(traces))
        log(f"{ds}: judge read {k + 1}: {j.summary()}")
    recs = []
    with open(out / "judgments.jsonl", "w", encoding="utf-8") as fh:
        for (r, i), t, s in zip(jobs, traces, scores, strict=True):
            occ = [rd.get(t.trace_id) for rd in reads]
            rec = {"read": r, "row": i, "uid": rows[i].get("_uid"), "trace_id": t.trace_id, "score": s,
                   "codes": [None if o is None else [x.code for x in o] for o in occ]}  # fmt: skip
            recs.append(rec)
            fh.write(json.dumps(rec) + "\n")
    res = stats(cfg, ds, recs, n)

    def flat(d):
        return {k: v for k, v in d.items() if not isinstance(v, (list, dict))} if isinstance(d, dict) else d

    res |= {"ds": ds, "rows": n, "taxonomy_status": manifest.get("status"), "taxonomy_codes": len(tax),
            "taxonomy_gate": flat(manifest.get("agreement") or {}),
            "taxonomy_acceptance": flat(manifest.get("acceptance") or {})}  # fmt: skip
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    print(report(ds, res), flush=True)
    return res


# ------------------------------------------------------------------------------------------- statistics (no model)

BENCH = {"toolhop": "toolhop", "bfcl": "bfcl", "bird": "bird", "lcb": "lcb", "gpqa": "gpqa", "natplan": "natplan"}


def saved_runs(ds: str, n: int) -> list[list[list[float]]]:
    """Score matrices (candidates x rows) of the saved GLM GEPA runs of the task with n PARETO rows (x7c's filter)."""
    data = REPO / "docs" / "fable-20261204" / "data"
    raw = json.load(gzip.open(data / "gepa_matrices.json.gz", "rt"))
    meta = json.loads((data / "run_meta.json").read_text(encoding="utf-8"))
    out = []
    for o in raw:
        if "error" in o:
            continue
        name = o["path"].split("/repo/runs/")[1].replace("/gepa_state.bin", "")
        m = meta.get(name, {})
        subs = o["subs"]
        if m.get("bench") != BENCH[ds] or "glm" not in (m.get("w") or "") or len(subs) < 4:
            continue
        if any(len(s) != n or any(x is None for x in s) for s in subs):
            continue
        out.append(subs)
    return out


def stats(cfg: dict, ds: str, recs: list[dict], n: int, n_boot: int | None = None) -> dict:
    c = cfg["fatetools"]
    n_boot = n_boot or c.get("n_boot", 2000)
    runs = saved_runs(ds, n)
    ok = [r for r in recs if all(x is not None for x in r["codes"])]
    by_row: dict[int, list[dict]] = {}
    for r in ok:
        by_row.setdefault(r["row"], []).append(r)
    base_rate = {i: sum(r["score"] >= 1 for r in v) / len(v) for i, v in by_row.items()}
    ncodes = {i: sum(len(set(r["codes"][0])) for r in v) / len(v) for i, v in by_row.items()}
    # alignment: base pass rate here vs mean seed score of the saved runs
    seed_mean = {i: sum(1.0 if R[0][i] >= 1 else 0.0 for R in runs) / len(runs) for i in range(n)} if runs else {}
    xs = [base_rate[i] for i in by_row if i in seed_mean]
    ys = [seed_mean[i] for i in by_row if i in seed_mean]
    align = _corr(xs, ys)
    # E7 (R5): a row is "matched" when the fresh base fails it at least matched_min_fails times over its reads
    fails = {i: sum(r["score"] < 1 for r in v) for i, v in by_row.items()}
    min_fails = c.get("matched_min_fails", 2)
    # fate units
    pairs = []  # (row, class rate, -ncodes, outcome, matched)
    for k, R in enumerate(runs):
        others = [S for j, S in enumerate(runs) if j != k]
        cand = [row for S in others for row in S]
        means = [sum(row) / n for row in R]
        best = max(range(len(R)), key=lambda c_: means[c_])
        for i in range(n):
            if R[0][i] < 1.0 and i in by_row:
                rate = sum(1.0 if row[i] >= 1 else 0.0 for row in cand) / len(cand)
                pairs.append((i, rate, -ncodes[i], int(R[best][i] >= 1.0), int(fails[i] >= min_fails)))
    passes = [r for r in ok if r["score"] >= 1]
    fails = [r for r in ok if r["score"] < 1]
    f1 = [int(bool(r["codes"][0])) for r in ok]
    f2 = [int(bool(r["codes"][1])) for r in ok] if c["judge_reads"] > 1 else f1
    return {
        "rollouts_judged": len(ok),
        "pass_rate": round(len(passes) / max(1, len(ok)), 4),
        "false_fire": round(sum(1 for r in passes if r["codes"][0]) / max(1, len(passes)), 4),
        "fail_fire": round(sum(1 for r in fails if r["codes"][0]) / max(1, len(fails)), 4),
        "any_code_kappa": round(kappa(f1, f2), 4),
        "saved_runs": len(runs),
        "alignment_corr": round(align, 4),
        "aligned": align >= c["rule"]["min_alignment"],
        "pairs": [list(p) for p in pairs],
        "fate_pairs": len(pairs),
        "auc_class_rate": round(auc([p[1] for p in pairs], [p[3] for p in pairs]), 4),
        "auc_adamast": round(auc([p[2] for p in pairs], [p[3] for p in pairs]), 4),
    }


def _corr(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 3:
        return float("nan")
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    sx = sum((x - mx) ** 2 for x in xs) ** 0.5
    sy = sum((y - my) ** 2 for y in ys) ** 0.5
    return sxy / (sx * sy) if sx and sy else float("nan")


def report(ds: str, r: dict) -> str:
    return (f"{ds}: rows {r.get('rows')} rollouts judged {r['rollouts_judged']} pass rate {r['pass_rate']}  taxonomy "
            f"{r.get('taxonomy_status')} ({r.get('taxonomy_codes')} codes) gate {r.get('taxonomy_gate')}\n"
            f"{ds}: AdaMAST fires on passes {r['false_fire']} / fails {r['fail_fire']}  any-code kappa "
            f"{r['any_code_kappa']}  saved runs {r['saved_runs']} alignment corr {r['alignment_corr']} "
            f"(aligned {r['aligned']})\n"
            f"{ds}: fate pairs {r['fate_pairs']}  AUC class rate {r['auc_class_rate']}  "
            f"AUC AdaMAST {r['auc_adamast']}")  # fmt: skip


def analyze(cfg: dict, results: dict) -> dict:
    """Fixed decision rule (docs/SCREENS.md, N3): pooled over the aligned tasks, bootstrap over (task, row)."""
    rule = cfg["fatetools"]["rule"]
    tasks = [ds for ds in cfg["datasets"] if results.get(ds) and "error" not in results[ds] and results[ds]["aligned"]]
    if not tasks:
        return {"verdict": "NO ANSWER", "tasks": []}
    if rule.get("kind") == "r5":
        return analyze_r5(cfg, results, tasks)
    clusters: dict[tuple[str, int], list[list]] = {}
    for ds in tasks:
        for p in results[ds]["pairs"]:
            clusters.setdefault((ds, p[0]), []).append(p)
    keys = sorted(clusters)

    def aucs(ks):
        ps = [p for k in ks for p in clusters[k]]
        y = [p[3] for p in ps]
        return auc([p[1] for p in ps], y), auc([p[2] for p in ps], y)

    a_r, a_a = aucs(keys)
    rng = random.Random(cfg.get("seed", 0))
    bs = [aucs([keys[rng.randrange(len(keys))] for _ in keys]) for _ in range(cfg["fatetools"].get("n_boot", 2000))]
    lo_r = q([b[0] for b in bs], 0.025)
    diffs = [b[0] - b[1] for b in bs]
    lo_d = q(diffs, 0.025)
    holds = a_r >= rule["min_auc"] and lo_r > rule["min_auc_lb"] and lo_d > 0
    verdict = "HOLDS" if holds else ("KILL" if a_r < rule["kill_auc"] else "INCONCLUSIVE")
    return {"tasks": tasks, "pairs": sum(len(v) for v in clusters.values()), "rows": len(keys),
            "auc_class_rate": round(a_r, 4),
            "auc_class_rate_ci": [round(lo_r, 4), round(q([b[0] for b in bs], 0.975), 4)],
            "auc_adamast": round(a_a, 4), "diff": round(a_r - a_a, 4),
            "diff_ci": [round(lo_d, 4), round(q(diffs, 0.975), 4)], "verdict": verdict}  # fmt: skip


def analyze_r5(cfg: dict, results: dict, tasks: list[str]) -> dict:
    """E7 (R5 of docs/GLITCHMAP-NEXT-FABLE-20261205.md; docs/SCREENS.md E7), fixed before the run. Primary set: fate
    pairs on matched rows (the fresh base fails the row >= matched_min_fails times). Pooled over the aligned tasks,
    bootstrap over (task, row) clusters:
      HOLDS AT N      AUC(history) - AUC(AdaMAST) lower bound > 0, and AUC(history) on the matched rows outside the
                      dead tier (history rate > dead) lower bound > 0.5
      DOES NOT HOLD   otherwise (the failing clause is reported)"""
    rule = cfg["fatetools"]["rule"]
    dead = rule.get("dead", 0.05)
    clusters: dict[tuple[str, int], list[list]] = {}
    for ds in tasks:
        for p in results[ds]["pairs"]:
            if p[4]:
                clusters.setdefault((ds, p[0]), []).append(p)
    keys = sorted(clusters)
    nd_keys = [k for k in keys if clusters[k][0][1] > dead]
    if len(keys) < 10 or len(nd_keys) < 5:
        return {"verdict": "NO ANSWER", "tasks": tasks, "rows": len(keys), "non_dead_rows": len(nd_keys)}

    def aucs(ks):
        ps = [p for k in ks for p in clusters[k]]
        y = [p[3] for p in ps]
        return auc([p[1] for p in ps], y), auc([p[2] for p in ps], y)

    rng = random.Random(cfg.get("seed", 0))
    nb = cfg["fatetools"].get("n_boot", 2000)
    a_h, a_a = aucs(keys)
    bs = [aucs([keys[rng.randrange(len(keys))] for _ in keys]) for _ in range(nb)]
    diffs = [b[0] - b[1] for b in bs]
    nd_h = aucs(nd_keys)[0]
    nd_bs = [aucs([nd_keys[rng.randrange(len(nd_keys))] for _ in nd_keys])[0] for _ in range(nb)]
    c1, c2 = q(diffs, 0.025) > 0, q(nd_bs, 0.025) > 0.5
    per_task = {}
    for ds in tasks:
        ks = [k for k in keys if k[0] == ds]
        per_task[ds] = {"rows": len(ks), "pairs": sum(len(clusters[k]) for k in ks)}

    def ci(xs):
        return [round(q(xs, 0.025), 4), round(q(xs, 0.975), 4)]

    return {"tasks": tasks, "pairs": sum(len(v) for v in clusters.values()), "rows": len(keys),
            "non_dead_rows": len(nd_keys), "per_task": per_task,
            "auc_history": round(a_h, 4), "auc_history_ci": ci([b[0] for b in bs]),
            "auc_adamast": round(a_a, 4), "auc_adamast_ci": ci([b[1] for b in bs]),
            "diff": round(a_h - a_a, 4), "diff_ci": ci(diffs),
            "auc_history_no_dead": round(nd_h, 4), "auc_history_no_dead_ci": ci(nd_bs),
            "clause_diff": c1, "clause_no_dead": c2,
            "verdict": "HOLDS AT N" if c1 and c2 else "DOES NOT HOLD"}  # fmt: skip


if __name__ == "__main__":
    print("run through ps.py (mode fatetools)", file=sys.stderr)
