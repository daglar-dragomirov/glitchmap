"""N1: AdaMAST's failure codes against the map's fate class, on the same failures.

Question: on the same base-program rollouts, do AdaMAST's codes discriminate failures from passes, and do they
predict a failure's FATE (will the optimizer's best program solve the row?) as well as the row's history does?

  traces   the 200 base-program rollouts AdaMAST's taxonomy was generated from (PARETO ids 100..299, one read each,
           results/xm-20261130/tax/<ds>/adamast-traces.jsonl; score in the record's metadata). These are the
           taxonomy's own training traces, which favours AdaMAST.
  codes    the accepted GLM AdaMAST taxonomy of the task (tax/<ds>/adamast/taxonomy.json) and the stock judge of the
           GEPA team's companion package (failure_taxonomy.LLMFailureJudge, the same prompt and parsing as the xm
           adamast arm; score-blind), GLM 5.3 Flash at its stock sampling, read TWICE per trace (test-retest)
  fate     unit = (row, saved GEPA run) where the run's seed program fails the row; outcome = the run's best
           program solves it (experiments/screens/data/gepa_fates.json, six xm runs per task, as in G6)
  class    the row's solve rate over every candidate of the OTHER saved GLM GEPA runs of the task (RIDER server
           states, docs/fable-20261204/data/gepa_matrices.json.gz; disjoint from the six fate runs):
           dead <= 5 %, hard <= 50 %, easy above (Fable x7)
Statistics: epsilon^2 of the outcome on a partition (as G6: sigscreen._eta2), bootstrap over rows; AdaMAST's
partition = the first code of read 1, "none" if no code. Per code: (i) lift P(fire|fail) - P(fire|pass) on the
200 traces, (ii) P(fire|pass), (iii) Cohen's kappa read 1 vs read 2, (iv) incremental epsilon^2 of class x fire over
class on the fate units. Reported, not in the rule: AUC of the class rate and of the number of codes; codes on A1's
labelled dead rows.

Decision rule (fixed before the run, docs/SCREENS.md N1), verdict in this order:
  MERGE           GLITCHMAP WINS and, on >= 2 tasks, at least one code passes (i) lb > 0, (ii) <= 5 %, (iii) kappa
                  lb >= 0.6 and (iv) lb > 0 (AdaMAST's certified codes become the MODE layer)
  GLITCHMAP WINS  on >= 2 tasks eps2(class) - eps2(AdaMAST first code) has a bootstrap lower bound > 0, and AdaMAST's
                  false-fire on passing rollouts, pooled over the tasks, is >= 15 %
  ADAMAST HOLDS   eps2(AdaMAST) >= eps2(class) - 0.02 on >= 2 tasks
  INCONCLUSIVE    otherwise

Called by ps.py when node.json has "mode": "fatejudge"; one subprocess per dataset.
"""

from __future__ import annotations

import gzip
import json
import math
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BENCH = {"hotpot": "hotpotqa", "hover": "hover", "ifbench": "ifbench"}
BY_NAME = [("hotpot", "hotpotqa"), ("hover", "hover"), ("ifbench", "ifbench")]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class _Trace:
    """The judge reads only trace_id, components and render(); the generation record carries all three
    (SegmentedTrace.to_generation_record: raw_trajectory = render(), metadata.components = components)."""

    def __init__(self, rec: dict):
        self.trace_id = str(rec["problem_id"])
        self.components = tuple(rec.get("metadata", {}).get("components") or ())
        self._text = rec["raw_trajectory"]

    def render(self) -> str:
        return self._text


def tax_dir(cfg: dict, ds: str) -> Path:
    return REPO / cfg["fatejudge"]["tax_root"] / ds


def run_one(cfg: dict, tag: str, ds: str, out_root: Path) -> dict:
    import xm  # experiments/xm on sys.path (ps.py puts it there)
    from failure_taxonomy import LLMFailureJudge, load_taxonomy

    c = cfg["fatejudge"]
    out = out_root / ds
    out.mkdir(parents=True, exist_ok=False)
    td = tax_dir(cfg, ds)
    recs = [json.loads(x) for x in (td / "adamast-traces.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(recs) == 200, len(recs)
    manifest = json.loads((td / "adamast" / "manifest.json").read_text(encoding="utf-8"))
    tax = load_taxonomy(td / "adamast" / "taxonomy.json")
    fsw, dspy, bench, roles = xm.setup(ds)
    judge_lm = xm.make_lm(dspy, f"{tag}-{ds}-judge", model=xm.STRONG)

    def judge_text(prompt: str) -> str:
        o = judge_lm(prompt)[0]
        return o["text"] if isinstance(o, dict) else o

    traces = [_Trace(r) for r in recs]
    reads = []
    for k in range(c["reads"]):
        j = LLMFailureJudge(taxonomy=tax, lm=judge_text, max_workers=c["threads"], log=log)
        res = j.judge(traces)
        reads.append(res)
        log(f"{ds}: read {k + 1}: {j.summary()}")
    rows = []
    with open(out / "judgments.jsonl", "w", encoding="utf-8") as fh:
        for i, (r, t) in enumerate(zip(recs, traces, strict=True)):
            occ = [rd.get(t.trace_id) for rd in reads]  # None = the judge failed on this trace in that read
            row = {"i": i, "id": 100 + i, "trace_id": t.trace_id, "score": float(r["metadata"]["score"]),
                   "reads": [None if o is None else [x.code for x in o] for o in occ],
                   "evidence": [None if o is None else [[x.code, x.component, x.evidence[:300]] for x in o]
                                for o in occ]}  # fmt: skip
            rows.append(row)
            fh.write(json.dumps(row) + "\n")
    res = stats(cfg, ds, rows)
    res |= {"ds": ds, "taxonomy_status": manifest.get("status"), "taxonomy_codes": len(tax),
            "judge_failures": [sum(1 for r in rows if r["reads"][k] is None) for k in range(c["reads"])]}  # fmt: skip
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(report(ds, res), flush=True)
    return res


# ------------------------------------------------------------------------------------------- statistics (no model)


def eps2(groups: list, ys: list[float]) -> float:
    """Epsilon squared (eta squared corrected for the number of groups), as sigscreen._eta2."""
    if len(ys) < 2:
        return 0.0
    m = sum(ys) / len(ys)
    tot = sum((y - m) ** 2 for y in ys)
    if tot == 0:
        return 0.0
    by: dict = {}
    for g, y in zip(groups, ys, strict=True):
        by.setdefault(g, []).append(y)
    ssb = sum(len(v) * (sum(v) / len(v) - m) ** 2 for v in by.values())
    k, n = len(by), len(ys)
    if k < 2 or n <= k:
        return 0.0
    msw = (tot - ssb) / (n - k)
    return (ssb - (k - 1) * msw) / tot


def auc(score: list[float], y: list[int]) -> float:
    pos = [s for s, t in zip(score, y, strict=True) if t]
    neg = [s for s, t in zip(score, y, strict=True) if not t]
    if not pos or not neg:
        return float("nan")
    w = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return w / (len(pos) * len(neg))


def kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def q(xs: list[float], p: float) -> float:
    xs = sorted(x for x in xs if not math.isnan(x))
    return xs[min(len(xs) - 1, max(0, int(p * len(xs))))] if xs else float("nan")


def row_rates(ds: str) -> dict[int, float]:
    """Solve rate of each PARETO row over every candidate of the saved GLM GEPA runs of the task (x7's filter)."""
    data = REPO / "docs" / "fable-20261204" / "data"
    raw = json.load(gzip.open(data / "gepa_matrices.json.gz", "rt"))
    meta = json.loads((data / "run_meta.json").read_text(encoding="utf-8"))
    labels = json.loads((data / "labels.json").read_text(encoding="utf-8"))
    num: dict[int, float] = {}
    den: dict[int, int] = {}
    for o in raw:
        if "error" in o:
            continue
        name = o["path"].split("/repo/runs/")[1].replace("/gepa_state.bin", "")
        bench = labels.get(name) or next((b for k, b in BY_NAME if k in name), None)
        w = meta.get(name, {}).get("w", "glm-5.3-flash" if name.startswith("loop/") else "?")
        subs = o["subs"]
        if bench != BENCH[ds] or "glm" not in (w or "") or "agent" in name or "rider" in name:
            continue
        if len(subs) < 8 or any(len(s) != 300 or any(x is None for x in s) for s in subs):
            continue
        for s in subs:
            for k, x in enumerate(s):
                num[k] = num.get(k, 0.0) + (1.0 if x >= 1.0 else 0.0)
                den[k] = den.get(k, 0) + 1
    return {k: num[k] / den[k] for k in den}


def cls(rate: float | None) -> str:
    if rate is None:
        return "unknown"
    return "dead" if rate <= 0.05 else ("hard" if rate <= 0.5 else "easy")


def stats(cfg: dict, ds: str, rows: list[dict], n_boot: int | None = None) -> dict:
    c = cfg["fatejudge"]
    n_boot = n_boot or c.get("n_boot", 2000)
    rates = row_rates(ds)
    fates = json.loads((HERE / "data" / "gepa_fates.json").read_text(encoding="utf-8"))["fates"][ds]
    ok = [r for r in rows if all(x is not None for x in r["reads"])]  # judged in every read
    first = {r["id"]: (r["reads"][0][0] if r["reads"][0] else "none") for r in ok}
    ncodes = {r["id"]: len(set(r["reads"][0])) for r in ok}
    klass = {r["id"]: cls(rates.get(r["id"])) for r in ok}
    # fate units: (row, run) with seed fail; outcome best solves
    units: dict[int, list[float]] = {}
    for r in ok:
        v = str(r["id"])
        for run in fates:
            sd = run["seed"].get(v)
            if sd is not None and sd < 1.0:
                units.setdefault(r["id"], []).append(1.0 if run["best"].get(v, 0.0) >= 1.0 else 0.0)
    ids = sorted(units)

    def e_pair(sample: list[int]) -> tuple[float, float]:
        g_c, g_a, ys = [], [], []
        for i in sample:
            for y in units[i]:
                g_c.append(klass[i])
                g_a.append(first[i])
                ys.append(y)
        return eps2(g_c, ys), eps2(g_a, ys)

    rng = random.Random(cfg.get("seed", 0))
    boots = [[ids[rng.randrange(len(ids))] for _ in ids] for _ in range(n_boot)]
    e_c, e_a = e_pair(ids)
    diffs = [a - b for a, b in (e_pair(s) for s in boots)]
    # AUC (reported): class rate vs number of AdaMAST codes (more codes = predicted less fixable)
    sc_r, sc_n, yy = [], [], []
    for i in ids:
        for y in units[i]:
            sc_r.append(rates.get(i, 0.0))
            sc_n.append(-ncodes[i])
            yy.append(int(y))
    # discrimination on the 200 traces
    passes = [r for r in ok if r["score"] >= 1.0]
    fails = [r for r in ok if r["score"] < 1.0]
    ff = [sum(1 for r in passes if r["reads"][k]) for k in range(len(ok[0]["reads"]))] if ok else []
    codes = sorted({x for r in ok for rd in r["reads"] for x in rd})
    per_code = {}
    trows = list(range(len(ok)))
    tboots = [[trows[rng.randrange(len(trows))] for _ in trows] for _ in range(n_boot)]
    for code in codes:
        f1 = [int(code in r["reads"][0]) for r in ok]
        f2 = [int(code in r["reads"][1]) for r in ok] if len(ok[0]["reads"]) > 1 else f1
        fail = [int(r["score"] < 1.0) for r in ok]

        def lift(s):
            a = [f1[t] for t in s if fail[t]]
            b = [f1[t] for t in s if not fail[t]]
            return (sum(a) / len(a) if a else 0.0) - (sum(b) / len(b) if b else 0.0)

        def kap(s):
            return kappa([f1[t] for t in s], [f2[t] for t in s])

        fire = {r["id"]: int(code in r["reads"][0]) for r in ok}

        def inc(sample):
            g0, g1, ys = [], [], []
            for i in sample:
                for y in units[i]:
                    g0.append(klass[i])
                    g1.append((klass[i], fire[i]))
                    ys.append(y)
            return eps2(g1, ys) - eps2(g0, ys)

        lifts = [lift(s) for s in tboots]
        kaps = [kap(s) for s in tboots]
        pp = sum(f1[t] for t in trows if not fail[t]) / max(1, len(passes))
        crit = {
            "lift_lb_gt_0": q(lifts, 0.025) > 0,
            "pass_fire_le_5pct": pp <= c["rule"]["max_pass_fire"],
            "kappa_lb_ge": q(kaps, 0.025) >= c["rule"]["min_kappa"],
        }
        # (iv) is the expensive one: bootstrapped only for a code that passes (i)-(iii)
        incs = [inc(s) for s in boots] if all(crit.values()) else [float("nan")]
        crit["incremental_lb_gt_0"] = q(incs, 0.025) > 0
        per_code[code] = {
            "fires_fail": sum(f1[t] for t in trows if fail[t]), "fires_pass": sum(f1[t] for t in trows if not fail[t]),
            "lift": round(lift(trows), 4), "lift_ci": [round(q(lifts, 0.025), 4), round(q(lifts, 0.975), 4)],
            "pass_fire": round(pp, 4), "kappa": round(kap(trows), 4),
            "kappa_ci": [round(q(kaps, 0.025), 4), round(q(kaps, 0.975), 4)],
            "incremental_eps2": round(inc(ids), 4),
            "incremental_ci": [round(q(incs, 0.025), 4), round(q(incs, 0.975), 4)],
            "passes_all": all(crit.values()), "criteria": crit,
        }  # fmt: skip
    # A1 labels on the dead rows inside 100..299 (reported)
    a1 = json.loads((HERE / "data" / "a1_labels.json").read_text(encoding="utf-8")).get(ds, {})
    a1_rows = {}
    for r in ok:
        lab = a1.get(str(r["id"]))
        if lab:
            a1_rows.setdefault(lab[0], []).append(int(bool(r["reads"][0])))
    return {
        "judged_rows": len(ok),
        "passes": len(passes),
        "fails": len(fails),
        "false_fire": [round(x / max(1, len(passes)), 4) for x in ff],
        "false_fire_counts": ff,
        "fail_fire": [round(sum(1 for r in fails if r["reads"][k]) / max(1, len(fails)), 4) for k in range(len(ff))],
        "fate_rows": len(ids),
        "fate_pairs": sum(len(v) for v in units.values()),
        "best_solves_share": round(
            sum(sum(v) for v in units.values()) / max(1, sum(len(v) for v in units.values())), 4
        ),
        "classes": {k: sum(1 for i in ids if klass[i] == k) for k in ("dead", "hard", "easy", "unknown")},
        "eps2_class": round(e_c, 4),
        "eps2_adamast": round(e_a, 4),
        "diff": round(e_c - e_a, 4),
        "diff_ci": [round(q(diffs, 0.025), 4), round(q(diffs, 0.975), 4)],
        "auc_class_rate": round(auc(sc_r, yy), 4),
        "auc_adamast_ncodes": round(auc(sc_n, yy), 4),
        "first_codes": {k: sum(1 for i in ids if first[i] == k) for k in sorted({first[i] for i in ids})},
        "codes_passing_all": sorted(k for k, v in per_code.items() if v["passes_all"]),
        "per_code": per_code,
        "a1_fire_share": {k: [sum(v), len(v)] for k, v in a1_rows.items()},
    }


def report(ds: str, r: dict) -> str:
    return (f"{ds}: judged {r['judged_rows']} (pass {r['passes']}, fail {r['fails']}), judge failures "
            f"{r['judge_failures']}  false-fire on passes {r['false_fire']}  fire on fails {r['fail_fire']}\n"
            f"{ds}: fate rows {r['fate_rows']} pairs {r['fate_pairs']} (best solves {r['best_solves_share']}) classes "
            f"{r['classes']}  eps2 class {r['eps2_class']}  eps2 AdaMAST {r['eps2_adamast']}  diff {r['diff']} "
            f"CI {r['diff_ci']}  AUC rate {r['auc_class_rate']} vs n-codes {r['auc_adamast_ncodes']}\n"
            f"{ds}: codes passing (i)-(iv): {r['codes_passing_all']}  A1 rows fired {r['a1_fire_share']}")  # fmt: skip


def analyze(cfg: dict, results: dict) -> dict:
    """Fixed decision rule (docs/SCREENS.md, N1)."""
    rule = cfg["fatejudge"]["rule"]
    per = {}
    for ds in cfg["datasets"]:
        r = results.get(ds)
        if not r or "error" in r:
            return {"per_dataset": per, "verdict": "NO ANSWER", "missing": ds}
        per[ds] = {"eps2_class": r["eps2_class"], "eps2_adamast": r["eps2_adamast"], "diff_ci": r["diff_ci"],
                   "win": r["diff_ci"][0] > 0, "holds": r["eps2_adamast"] >= r["eps2_class"] - rule["holds_margin"],
                   "merge": bool(r["codes_passing_all"])}  # fmt: skip
    ffc = sum(results[ds]["false_fire_counts"][0] for ds in cfg["datasets"])
    npass = sum(results[ds]["passes"] for ds in cfg["datasets"])
    ff = ffc / max(1, npass)
    wins = sum(v["win"] for v in per.values()) >= 2 and ff >= rule["min_false_fire"]
    merge = wins and sum(v["merge"] for v in per.values()) >= 2
    holds = sum(v["holds"] for v in per.values()) >= 2
    verdict = "MERGE" if merge else "GLITCHMAP WINS" if wins else "ADAMAST HOLDS" if holds else "INCONCLUSIVE"
    return {"per_dataset": per, "false_fire_pooled": round(ff, 4), "verdict": verdict}


if __name__ == "__main__":
    print("run through ps.py (mode fatejudge)", file=sys.stderr)
