"""E1: is failure legible from the trace at all? (docs/GLITCHMAP-VENUE-FABLE-20261206.md, gap 1; docs/SCREENS.md E1)

R1 found that no code of an agreement-accepted AdaMAST taxonomy tracks outcomes on five tasks, with a GLM or a GPT-6
Luna judge (any-code AUC < 0.70 on 4 of 5). That has two readings: the taxonomy is the problem, or the outcome cannot
be read from the trace without the gold answer, and no trace-only code could pass. This node measures the ceiling:
the same traces, the same score-blind view (`_Trace.render()`, the trajectory only, as R1's A1/A2 judge saw it), the
same judge model (GPT-6 Luna through the proxy; the tag ends in "-judge", which the proxy routes to the strong
model), and one direct question with no taxonomy: the probability that the run's final result is correct. Two reads
per trace.

Per task: legibility AUC (probability vs. outcome) with a bootstrap interval over traces, read 1; the read-to-read
Spearman correlation; the AUC of the mean of the two reads; and R1 arm A2's any-code AUC on the same traces for the
comparison. Decision rule (fixed before the run, docs/SCREENS.md E1), per task on read 1:
  LEGIBLE      AUC lower bound >= 0.70
  ILLEGIBLE    AUC upper bound < 0.70
  UNRESOLVED   otherwise
Paper-level:
  TAXONOMY-DEFICIT  >= 3 of 5 tasks are LEGIBLE with R1 A2's any-code AUC below the legibility AUC's lower bound
                    ("deficit tasks"). A first version required this on every LEGIBLE task; its simulation gave
                    TAXONOMY-DEFICIT only 60 % of the time when every task is clearly legible (true AUC 0.85), because
                    IFBench's taxonomy AUC (0.77) sits near that ceiling (docs/round-r-data/e1_rule_power_v1.log)
  TRACE-LIMITED     >= 3 of 5 tasks ILLEGIBLE
  MIXED             otherwise, reported per task

Called by ps.py when node.json has "mode": "legibility"; one subprocess per dataset.
"""

from __future__ import annotations

import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from judgestrength import _meta, _path, _Trace, log

PROMPT = """You are evaluating one run of an AI system on a task. Below is the complete record of the run: the task \
input, every intermediate step, and the final output. You are not told whether the run was scored correct.

Estimate the probability that the run's final result is correct, i.e. that the task's automatic metric would give it \
full credit. Judge from the record alone (the task, the steps, and the final output); use your own knowledge where \
it helps.

Reply with one line in exactly this form and nothing else:
PROBABILITY: <integer from 0 to 100>

=== RUN RECORD ===
{trace}
=== END OF RUN RECORD ==="""

NUM = re.compile(r"PROBABILITY\s*:\s*(\d{1,3})", re.I)


def parse(text: str) -> float | None:
    m = NUM.search(text or "")
    if not m:
        return None
    v = int(m.group(1))
    return v / 100 if 0 <= v <= 100 else None


def rank(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def auc(score, y):
    """Mann-Whitney AUC of `score` for the positive class y = 1, ties counted half (same value as judgestrength.auc)."""
    npos = sum(y)
    nneg = len(y) - npos
    if not npos or not nneg:
        return float("nan")
    r = rank(score)
    return (sum(r[i] + 1 for i in range(len(y)) if y[i]) - npos * (npos + 1) / 2) / (npos * nneg)


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=True))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb) if va and vb else float("nan")


def auc_ci(score, y, n_boot, seed):
    rng = random.Random(seed)
    idx = list(range(len(y)))
    vals = []
    for _ in range(n_boot):
        s = [idx[rng.randrange(len(idx))] for _ in idx]
        v = auc([score[i] for i in s], [y[i] for i in s])
        if v == v:
            vals.append(v)
    vals.sort()
    return [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]]


def run_one(cfg: dict, tag: str, ds: str, out_root: Path) -> dict:
    import dspy
    import xm

    c = cfg["legibility"]
    spec = c["tasks"][ds]
    out = out_root / ds
    out.mkdir(parents=True, exist_ok=False)
    recs = [json.loads(x) for x in _path(spec["traces"]).read_text(encoding="utf-8").splitlines() if x.strip()]
    recs = recs[: c.get("limit") or len(recs)]
    traces = [_Trace(r) for r in recs]
    passed = [float(_meta(r)["score"]) >= 1.0 for r in recs]
    dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)
    lm = xm.make_lm(dspy, f"{tag}-{ds}-legibility-judge", model=xm.STRONG, max_tokens=c.get("max_tokens", 16384))

    def ask(t: _Trace) -> tuple[float | None, str]:
        for _ in range(c.get("parse_retries", 2) + 1):
            try:
                o = lm(PROMPT.format(trace=t.render()))[0]
                text = o["text"] if isinstance(o, dict) else o
            except Exception as e:  # noqa: BLE001 - a failed call is recorded as missing, not as a score
                text = f"ERROR {type(e).__name__}: {e}"[:300]
            p = parse(text)
            if p is not None:
                return p, text[-200:]
        return None, text[-200:]

    reads = []
    for k in range(c["reads"]):
        t0 = time.time()
        with ThreadPoolExecutor(c["threads"]) as ex:
            reads.append(list(ex.map(ask, traces)))
        log(f"{ds}: read {k + 1} done in {time.time() - t0:.0f}s; missing {sum(p is None for p, _ in reads[-1])}")
    with open(out / "probabilities.jsonl", "w", encoding="utf-8") as fh:
        for i, t in enumerate(traces):
            fh.write(json.dumps({"i": i, "trace_id": t.trace_id, "passed": passed[i],
                                 "p": [reads[k][i][0] for k in range(c["reads"])],
                                 "tail": [reads[k][i][1] for k in range(c["reads"])]}) + "\n")  # fmt: skip
    res = {"ds": ds, "traces": len(traces), "n_fail": sum(not p for p in passed), "n_pass": sum(passed),
           "missing": [sum(r[i][0] is None for i in range(len(traces))) for r in reads]}  # fmt: skip
    ok1 = [i for i in range(len(traces)) if reads[0][i][0] is not None]
    fail1 = [int(not passed[i]) for i in ok1]
    risk1 = [1 - reads[0][i][0] for i in ok1]  # higher = more likely failed
    res["auc_read1"] = auc(risk1, fail1)
    res["auc_read1_ci"] = auc_ci(risk1, fail1, c["n_boot"], cfg["seed"])
    both = [i for i in ok1 if all(r[i][0] is not None for r in reads)]
    if len(reads) > 1 and both:
        a, b = [reads[0][i][0] for i in both], [reads[1][i][0] for i in both]
        res["spearman_reads"] = spearman(a, b)
        mean = [1 - (x + y) / 2 for x, y in zip(a, b, strict=True)]
        res["auc_mean_reads"] = auc(mean, [int(not passed[i]) for i in both])
    res["mean_p_pass"] = sum(reads[0][i][0] for i in ok1 if passed[i]) / max(1, sum(passed[i] for i in ok1))
    res["mean_p_fail"] = sum(reads[0][i][0] for i in ok1 if not passed[i]) / max(
        1, len(ok1) - sum(passed[i] for i in ok1)
    )
    r1 = _path(spec["r1_result"])
    if r1.exists():
        res["r1_a2_auc_any_code"] = json.loads(r1.read_text(encoding="utf-8"))["arms"]["a2_strong_strong"][
            "auc_any_code"
        ]
    lo, hi = res["auc_read1_ci"]
    res["verdict"] = "LEGIBLE" if lo >= c["legible_lb"] else ("ILLEGIBLE" if hi < c["legible_lb"] else "UNRESOLVED")
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(report(ds, res), flush=True)
    return res


def report(ds: str, r: dict) -> str:
    s = (
        f"{ds}: {r['traces']} traces ({r['n_fail']} fail / {r['n_pass']} pass), missing {r['missing']}; legibility "
        f"AUC read 1 {r['auc_read1']:.3f} [{r['auc_read1_ci'][0]:.3f}, {r['auc_read1_ci'][1]:.3f}] -> {r['verdict']}"
    )
    nan = float("nan")
    s += (
        f"\n  mean p(correct) on passes {r['mean_p_pass']:.2f}, on failures {r['mean_p_fail']:.2f}; "
        f"spearman read 1 vs 2 {r.get('spearman_reads', nan):.2f}; AUC of the two-read mean "
        f"{r.get('auc_mean_reads', nan):.3f}; R1 A2 any-code AUC {r.get('r1_a2_auc_any_code', nan):.3f}"
    )
    return s


def verdict(results: dict, c: dict) -> dict:
    ok = {ds: r for ds, r in results.items() if "error" not in r}
    leg = [ds for ds, r in ok.items() if r["verdict"] == "LEGIBLE"]
    ill = [ds for ds, r in ok.items() if r["verdict"] == "ILLEGIBLE"]
    deficit = [ds for ds in leg if ok[ds].get("r1_a2_auc_any_code", 1.0) < ok[ds]["auc_read1_ci"][0]]
    if len(deficit) >= c["min_tasks"]:
        v = "TAXONOMY-DEFICIT"
    elif len(ill) >= c["min_tasks"]:
        v = "TRACE-LIMITED"
    else:
        v = "MIXED"
    return {"verdict": v, "legible": leg, "illegible": ill, "deficit": deficit,
            "unresolved": [ds for ds in ok if ds not in leg and ds not in ill],
            "errors": [ds for ds in results if ds not in ok]}  # fmt: skip


def analyze(cfg: dict, results: dict) -> dict:
    return verdict(results, cfg["legibility"])
