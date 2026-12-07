"""R1: judge strength - is N1's "no AdaMAST code tracks outcomes" about agreement-gated taxonomies, or about GLM?

N1 (HotpotQA, HoVer, IFBench) and N3 (ToolHop, BFCL) judged AdaMAST taxonomies with GLM 5.3 Flash, score-blind, and
glitchmap.referee certified no code. R2 showed the referee can certify (CALIBRATED, 3 of 3 tasks). This node swaps the
judge (docs/GLITCHMAP-NEXT-FABLE-20261205.md, node R1):

  traces  N1's 200 base-program rollouts per QA task (results/xm-20261130/tax/<ds>/adamast-traces.jsonl) and N3's
          150 / 147 rollouts on ToolHop / BFCL (N3's run directory, fixed in node.json). No task-model call.
  A0      GLM taxonomy + GLM judge: N1's / N3's saved judgments (docs/round-n-data/n1, n3), not re-run
  A1      the same GLM taxonomy + the strong judge (GPT-6 Luna through the proxy), stock LLMFailureJudge, score-blind
  A2      a Luna-built AdaMAST taxonomy + the Luna judge. QA tasks: the existing Luna taxonomies
          (results/xm-luna-20261202/tax/<ds>/adamast; HotpotQA `review_required`, used as returned). Tool tasks:
          generated here by the stock AdaMAST generator (experiments/xm/adamast_gen.py) on the same traces.
  reads   two judge reads per trace and arm; glitchmap.referee with R2's settings (pass-fire <= 5 %, kappa lower
          bound >= 0.6, >= 8 fires)

Decision rule (fixed before the run, docs/SCREENS.md R1), on arm A2, in this order:
  JUDGE-DEPENDENT    pooled pass-fire < 15 %, or a code is certified on >= 2 of the 5 tasks
  JUDGE-INDEPENDENT  pooled pass-fire >= 15 % with bootstrap lower bound >= 10 %, the any-code detector's failure AUC
                     < 0.70 on >= 3 of 5 tasks, and no more than one task has a certified code
  MIXED              otherwise, reported per task
Pass-fire = share of passing traces on which any code fires (read 1), as the referee's pass_fire_any.

R6 (frontier judge, docs/SCREENS.md R6) reuses this module on one task: node.json "arms": ["a2"] skips A1, and
"rule": "r6" applies the one-task rule of verdict_one():
  FRONTIER-DEPENDENT    a code is certified with a lift lower bound >= 0.10, or pass-fire < 15 %
  MIXED                 a code is certified, but only with a smaller lift lower bound (what a Luna-like judge
                        reaches by chance, docs/round-r-data/r6_rule_power.py)
  FRONTIER-INDEPENDENT  no code is certified and pass-fire has a bootstrap lower bound >= 10 %
  MIXED                 otherwise
The any-code AUC is reported, not gated.
E2 (docs/SCREENS.md E2) reuses it with a second task model: a task's "harvest": true makes fresh base-program
rollouts on N1's rows first (`harvest`, the proxy serving TASK_MODEL), no "a0" skips the GLM arm, and "min_low_auc": 2
adapts R1's AUC condition to three tasks.
E5 (docs/SCREENS.md E5) reuses it with MAST's 14 modes as the taxonomy of both arms (tax_glm = tax_strong = MAST) on
R1's traces: "a1_judge": "glm" makes A1 the GLM judge (score-blind; R2's arm c was the score-aware GLM judge), A2 is
the Luna judge; R1's rule on A2.
R6b (child of R6) completes R6's reads: the task's "reuse_a2" names R6's judgments.jsonl and "tax_strong" R6's
taxonomy, and only reads missing there are judged; same rule.

Called by ps.py when node.json has "mode": "judgestr"; one subprocess per dataset.
"""

from __future__ import annotations

import ast
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _meta(rec: dict) -> dict:
    m = rec.get("metadata") or {}
    if isinstance(m, str):
        try:
            m = ast.literal_eval(m)
        except (ValueError, SyntaxError):
            m = {}
    return m if isinstance(m, dict) else {}


class _Trace:
    """What the stock judge reads: trace_id, components, render(). Score-blind (the trajectory only), as in N1."""

    def __init__(self, rec: dict):
        self.trace_id = str(rec["problem_id"])
        self.components = tuple(_meta(rec).get("components") or ())
        self._text = rec["raw_trajectory"]

    def render(self) -> str:
        return self._text


def _path(p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else REPO / p


def saved_a0(path: Path) -> tuple[list[str], list[bool], list[list]]:
    """N1 rows carry 'reads', N3 rows 'codes': [read 1 codes, read 2 codes] (None = judge failed)."""
    ids, passed, reads = [], [], []
    for x in path.read_text(encoding="utf-8").splitlines():
        if not x.strip():
            continue
        o = json.loads(x)
        ids.append(str(o["trace_id"]))
        passed.append(float(o["score"]) >= 1.0)
        reads.append(o.get("reads", o.get("codes")))
    return ids, passed, reads


def judge(cfg, tag, ds, name, tax_path, traces, saved=None):
    """Two (cfg reads) judge reads per trace. `saved`: per trace a list of earlier reads (code lists, None = missing);
    only the missing reads are judged now (R6b completes R6's read 2, cut by the proxy cap)."""
    import dspy
    import xm
    from failure_taxonomy import LLMFailureJudge, load_taxonomy

    c = cfg["judgestr"]
    dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)
    tax = load_taxonomy(tax_path)
    if name == "a1" and c.get("a1_judge") == "glm":  # E5: GLM judge; a tag not ending in -judge stays on pinned GLM
        lm = xm.make_lm(dspy, f"{tag}-{ds}-{name}-glmread")
    else:
        lm = xm.make_lm(dspy, f"{tag}-{ds}-{name}-judge", model=xm.STRONG)

    def judge_text(prompt: str) -> str:
        o = lm(prompt)[0]
        return o["text"] if isinstance(o, dict) else o

    out = [[None] * c["reads"] if saved is None else list(saved[i]) for i in range(len(traces))]
    for k in range(c["reads"]):
        todo = [t for i, t in enumerate(traces) if out[i][k] is None]
        if not todo:
            continue
        j = LLMFailureJudge(taxonomy=tax, lm=judge_text, max_workers=c["threads"], log=log)
        rd = j.judge(todo)
        log(f"{ds} {name}: read {k + 1}: {len(todo)} traces judged now; {j.summary()}")
        for i, t in enumerate(traces):
            if out[i][k] is None and rd.get(t.trace_id) is not None:
                out[i][k] = [x.code for x in rd[t.trace_id]]
    return out, len(tax)


def generate_taxonomy(cfg, tag, ds, traces_path: Path, out: Path) -> Path:
    import xm

    c = cfg["judgestr"]
    tdir = out / "adamast-strong"
    env = dict(os.environ, OPENAI_BASE_URL=f"{xm.PROXY}/t/{tag}-{ds}-adamast-gen/v1", OPENAI_API_KEY="proxy",
               PYTHONUTF8="1")  # fmt: skip
    cmd = [c["adamast_python"], str(REPO / "experiments" / "xm" / "adamast_gen.py"), str(traces_path), str(tdir),
           xm.STRONG]  # fmt: skip
    t0 = time.time()
    rc = subprocess.run(cmd, env=env).returncode
    log(f"{ds}: strong AdaMAST generation exit {rc} in {time.time() - t0:.0f}s")
    return tdir


def auc(score: list[float], y: list[int]) -> float:
    pos = [s for s, t in zip(score, y, strict=True) if t]
    neg = [s for s, t in zip(score, y, strict=True) if not t]
    if not pos or not neg:
        return float("nan")
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def referee_of(cfg, passed, reads):
    from glitchmap.referee import Rollout, referee

    c = cfg["judgestr"]
    rs = [Rollout(100 + i, p, r[0], r[1]) for i, (p, r) in enumerate(zip(passed, reads, strict=True)) if None not in r]
    rep = referee(rs, max_pass_fire=c["max_pass_fire"], min_kappa=c["min_kappa"], min_fires=c["min_fires"],
                  n_boot=c["n_boot"], seed=cfg["seed"])  # fmt: skip
    codes = {k: {"fires_fail": v.fires_fail, "fires_pass": v.fires_pass, "lift": round(v.lift, 4),
                 "lift_ci": [round(x, 4) for x in v.lift_ci], "pass_fire": round(v.pass_fire, 4),
                 "kappa": None if v.kappa is None else round(v.kappa, 4),
                 "kappa_ci": None if v.kappa_ci is None else [round(x, 4) for x in v.kappa_ci],
                 "criteria": v.criteria, "certified": v.certified} for k, v in rep.codes.items()}  # fmt: skip
    fail = [int(not r.passed) for r in rs]
    any_code = [float(bool(r.codes)) for r in rs]
    n_codes = [float(len(set(r.codes))) for r in rs]
    return {"rollouts": len(rs), "n_fail": rep.n_fail, "n_pass": rep.n_pass,
            "pass_fires": sum(1 for r in rs if r.passed and r.codes),
            "pass_fire_any": round(rep.pass_fire_any, 4), "fail_fire_any": round(rep.fail_fire_any, 4),
            "auc_any_code": auc(any_code, fail), "auc_n_codes": auc(n_codes, fail),
            "certified": rep.certified, "codes": codes,
            "judge_failures": [sum(1 for r in reads if r[j] is None) for j in range(2)]}  # fmt: skip


def harvest(cfg: dict, tag: str, ds: str, out: Path) -> Path:
    """E2: fresh base-program rollouts on N1's taxonomy rows (PARETO[100:300]), exactly as `xm.py harvest` made N1's
    traces, with the task model the proxy serves (TASK_MODEL; E2: deepseek-v4-flash). Writes adamast-traces.jsonl."""
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    import xm
    from failure_taxonomy import harvest_traces, write_generation_traces

    from glitchmap.integrations.gepa import segment_dspy_batch

    c = cfg["judgestr"]
    fsw, dspy, bench, roles = xm.setup(ds)
    dspy.configure(lm=xm.make_lm(dspy, f"{tag}-{ds}-harvest-task"))
    rows = xm.splits(roles, 0)["tax"][: c.get("limit") or None]
    program = bench.make_program()()
    names, fb = xm.names_map(bench), xm.feedback_fn(bench)

    def one(row):
        ex = bench.example(row)
        pred, trace = xm.run_capture(dspy, program, ex)
        try:
            s = float(bench.score(ex, pred))
        except Exception:  # noqa: BLE001 - an unscorable prediction scores 0, as in xm.py harvest
            s = 0.0
        return ex, pred, trace, s

    t0 = time.time()
    with ThreadPoolExecutor(c.get("harvest_threads", 8)) as pool:
        res = list(pool.map(one, rows))
    batch = SimpleNamespace(trajectories=[{"example": ex, "prediction": p, "trace": t} for ex, p, t, _ in res],
                            scores=[s for *_, s in res])  # fmt: skip
    seg = segment_dspy_batch(batch, names, feedback=fb)
    hdir = out / "harvest"
    hdir.mkdir()
    write_generation_traces(harvest_traces(seg, tasks=[r["inputs"] for r in seg.trajectories]),
                            hdir / "adamast-traces.jsonl")  # fmt: skip
    log(f"{ds}: harvest {len(res)} traces in {time.time() - t0:.0f}s, pass rate "
        f"{sum(s >= 1.0 for *_, s in res) / max(1, len(res)):.3f}")  # fmt: skip
    return hdir / "adamast-traces.jsonl"


def run_one(cfg: dict, tag: str, ds: str, out_root: Path) -> dict:
    c = cfg["judgestr"]
    spec = c["tasks"][ds]
    out = out_root / ds
    out.mkdir(parents=True, exist_ok=False)
    tp = harvest(cfg, tag, ds, out) if spec.get("harvest") else _path(spec["traces"])
    recs = [json.loads(x) for x in tp.read_text(encoding="utf-8").splitlines() if x.strip()]
    n = c.get("limit") or len(recs)
    recs = recs[:n]
    passed = [float(_meta(r)["score"]) >= 1.0 for r in recs]
    traces = [_Trace(r) for r in recs]
    if spec.get("a0"):
        a0_ids, a0_passed, a0_reads = saved_a0(_path(spec["a0"]))
        assert a0_ids[:n] == [t.trace_id for t in traces], f"{ds}: A0's trace ids are not the traces' ids"
        assert a0_passed[:n] == passed, f"{ds}: A0's outcomes are not the traces' outcomes"
    if spec.get("tax_strong"):
        tax_strong = _path(spec["tax_strong"])
    else:
        sub = out / "traces.jsonl"
        sub.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
        tax_strong = generate_taxonomy(cfg, tag, ds, sub, out) / "taxonomy.json"
    manifest = tax_strong.parent / "manifest.json"
    status = json.loads(manifest.read_text(encoding="utf-8")).get("status") if manifest.exists() else None
    run_arms = c.get("arms", ["a1", "a2"])
    a1, k1 = judge(cfg, tag, ds, "a1", _path(spec["tax_glm"]), traces) if "a1" in run_arms else (None, None)
    saved_a2 = None
    if spec.get("reuse_a2"):  # earlier A2 reads of these traces (judgments.jsonl of an earlier node)
        prev = {}
        for x in _path(spec["reuse_a2"]).read_text(encoding="utf-8").splitlines():
            if x.strip():
                o = json.loads(x)
                prev[o["trace_id"]] = o
        assert all(prev[t.trace_id]["passed"] == p for t, p in zip(traces, passed, strict=True)), f"{ds}: outcomes"
        saved_a2 = [prev[t.trace_id]["a2"] for t in traces]
        log(f"{ds}: reusing A2 reads, missing per read {[sum(s[k] is None for s in saved_a2) for k in range(2)]}")
    a2, k2 = judge(cfg, tag, ds, "a2", tax_strong, traces, saved_a2)
    with open(out / "judgments.jsonl", "w", encoding="utf-8") as fh:
        for i, r in enumerate(recs):
            fh.write(json.dumps({"i": i, "trace_id": traces[i].trace_id, "passed": passed[i],
                                 "a1": None if a1 is None else a1[i], "a2": a2[i]}) + "\n")  # fmt: skip
    arms = {"a0_glm_glm": referee_of(cfg, a0_passed[:n], a0_reads[:n])} if spec.get("a0") else {}
    if a1 is not None:
        arms["a1_glm_strong"] = referee_of(cfg, passed, a1)
    arms["a2_strong_strong"] = referee_of(cfg, passed, a2)
    res = {"ds": ds, "traces": len(recs), "traces_path": str(tp), "pass_rate": sum(passed) / max(1, len(passed)),
           "taxonomy_codes": {"glm": k1, "strong": k2},
           "strong_taxonomy": str(tax_strong), "strong_taxonomy_status": status, "arms": arms}  # fmt: skip
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    print(report(ds, res), flush=True)
    return res


def report(ds: str, r: dict) -> str:
    s = f"{ds}: {r['traces']} traces, codes glm {r['taxonomy_codes']['glm']} / strong {r['taxonomy_codes']['strong']}"
    s += f" (strong taxonomy {r['strong_taxonomy_status']})"
    for k, a in r["arms"].items():
        s += (f"\n  {k:17s} fail {a['n_fail']} / pass {a['n_pass']}  fires on passes {a['pass_fire_any']:.0%}, on "
              f"failures {a['fail_fire_any']:.0%}  AUC any {a['auc_any_code']:.2f} n-codes {a['auc_n_codes']:.2f}  "
              f"certified {a['certified']}  judge failures {a['judge_failures']}")  # fmt: skip
        for code, v in sorted(a["codes"].items(), key=lambda kv: -kv[1]["lift"])[:3]:
            s += (f"\n     {code[:40]:40s} {v['fires_fail']}/{v['fires_pass']} lift {v['lift']:+.3f} {v['lift_ci']} "
                  f"pass-fire {v['pass_fire']:.1%} kappa {v['kappa']} {v['kappa_ci']}")  # fmt: skip
    return s


def verdict(arms: dict[str, dict], c: dict, seed: int = 0) -> dict:
    """The rule on one arm's per-task referee results (also what docs/round-r-data/r1_rule_power.py simulates)."""
    fires = sum(a["pass_fires"] for a in arms.values())
    passes = sum(a["n_pass"] for a in arms.values())
    pf = fires / passes if passes else float("nan")
    # bootstrap the pooled rate over passing traces (binomial within each task, as a resample of its passes)
    rng = random.Random(seed)
    bs = []
    for _ in range(c["n_boot"]):
        f = 0
        for a in arms.values():
            p = a["pass_fires"] / a["n_pass"] if a["n_pass"] else 0.0
            f += sum(rng.random() < p for _ in range(a["n_pass"]))
        bs.append(f / passes)
    bs.sort()
    lo = bs[int(0.025 * len(bs))]
    cert_tasks = [ds for ds, a in arms.items() if a["certified"]]
    low_auc = [ds for ds, a in arms.items() if a["auc_any_code"] == a["auc_any_code"] and a["auc_any_code"] < 0.70]
    if pf < c["dep_pass_fire"] or len(cert_tasks) >= 2:
        v = "JUDGE-DEPENDENT"
    elif (
        pf >= c["dep_pass_fire"]
        and lo >= c["indep_pass_fire_lb"]
        and len(low_auc) >= c.get("min_low_auc", 3)
        and len(cert_tasks) <= 1
    ):  # E2 (three tasks): min_low_auc 2
        v = "JUDGE-INDEPENDENT"
    else:
        v = "MIXED"
    return {"pooled_pass_fire": pf, "pooled_pass_fire_lb": lo, "certified_tasks": cert_tasks,
            "low_auc_tasks": low_auc, "verdict": v}  # fmt: skip


def verdict_one(arms: dict[str, dict], c: dict, seed: int = 0) -> dict:
    """R6's one-task rule (docs/SCREENS.md R6; simulated in docs/round-r-data/r6_rule_power.py). Same pooled pass-fire
    and bootstrap as verdict(); the AUC is reported, not gated."""
    v = verdict(arms, c, seed)
    pf, lo, cert = v["pooled_pass_fire"], v["pooled_pass_fire_lb"], v["certified_tasks"]
    strong = [f"{ds}:{k}" for ds, a in arms.items() for k, x in a["codes"].items()
              if x["certified"] and x["lift_ci"][0] >= c["strong_lift_lb"]]  # fmt: skip
    v["strong_certified"] = strong
    if strong or pf < c["dep_pass_fire"]:
        v["verdict"] = "FRONTIER-DEPENDENT"
    elif cert:
        v["verdict"] = "MIXED"  # certified, but with a lift no larger than a Luna-like judge reaches by chance
    elif lo >= c["indep_pass_fire_lb"]:
        v["verdict"] = "FRONTIER-INDEPENDENT"
    else:
        v["verdict"] = "MIXED"
    return v


def analyze(cfg: dict, results: dict) -> dict:
    """Fixed decision rule (docs/SCREENS.md, R1; R6 with "rule": "r6"): on arm A2; the other arms get the same
    summary, reported."""
    c = cfg["judgestr"]
    for ds in cfg["datasets"]:
        r = results.get(ds)
        if not r or "error" in r:
            return {"verdict": "NO ANSWER", "missing": ds}
    rule = verdict_one if c.get("rule") == "r6" else verdict
    out = {}
    for arm in results[cfg["datasets"][0]]["arms"]:
        out[arm] = rule({ds: results[ds]["arms"][arm] for ds in cfg["datasets"]}, c, cfg["seed"])
    return {"arms": out, "verdict": out["a2_strong_strong"]["verdict"]}


if __name__ == "__main__":
    print("run through ps.py (mode judgestr)", file=sys.stderr)
