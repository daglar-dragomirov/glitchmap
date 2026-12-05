"""R2: positive control for the referee - can `glitchmap.referee` say yes at all?

N1 certified no code of AdaMAST's taxonomies. That is only informative if the referee certifies a code that does track
outcomes. This node feeds it three taxonomies on N1's traces (docs/GLITCHMAP-NEXT-FABLE-20261205.md, D2):

  traces  the 200 base-program rollouts per task of N1 (results/xm-20261130/tax/<ds>/adamast-traces.jsonl), and the
          same rollouts as GLITCHMAP records with gold and the metric's feedback (glitchmap-traces.jsonl, same order)
  arm a   the deterministic signatures G5 / G5r certified (experiments/screens/data/g5/{g5,g5r}/<ds>/result.json),
          executed on all 200 records. $0. Deterministic, so read 2 = read 1. In-sample for half A of each split.
  arm b   the stock AdaMAST judge (failure_taxonomy.LLMFailureJudge) with the accepted GLM taxonomy, as in N1, but the
          trace ends with the metric's verdict and feedback (a score-aware judge). GLM 5.3 Flash, two reads.
  arm c   MAST's 14 failure modes (Cemri et al., arXiv 2503.13657, verified with orx paper; definitions paraphrased in
          experiments/screens/data/mast_taxonomy.json), judged exactly as arm b. Reported, not in the rule.

Referee: glitchmap.referee with criteria (i) lift lower bound > 0, (ii) pass-fire <= 5 %, (iii) re-read kappa lower
bound >= 0.6, and >= 8 fires; (iv) is not computed (no gate).

Decision rule (fixed before the run, docs/SCREENS.md R2):
  CALIBRATED  on >= 2 of the 3 tasks, arm a or arm b has at least one certified code
  TOO STRICT  otherwise; then, once and before any other node reports a certification count, (ii) becomes "upper
              bound of pass-fire <= 10 %" and (iii) "kappa >= 0.6, lower bound >= 0.4"

Called by ps.py when node.json has "mode": "refctl"; one subprocess per dataset.
"""

from __future__ import annotations

import ast
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _meta(rec: dict) -> dict:
    m = rec.get("meta") or {}
    if isinstance(m, str):
        try:
            m = ast.literal_eval(m)
        except (ValueError, SyntaxError):
            m = {}
    return m if isinstance(m, dict) else {}


class _Trace:
    """What the stock judge reads (trace_id, components, render()), with the metric's verdict appended."""

    def __init__(self, rec: dict, outcome: str):
        self.trace_id = str(rec["problem_id"])
        self.components = tuple(rec.get("metadata", {}).get("components") or ())
        self._text = rec["raw_trajectory"] + outcome

    def render(self) -> str:
        return self._text


def outcome_block(g: dict, max_feedback: int) -> str:
    fb = str(_meta(g).get("feedback") or "").strip()
    return (f"\n\n[OUTCOME - the task metric's verdict on this run]\nscore: {float(g['score']):.2f} (1.00 = correct)\n"
            f"metric feedback: {fb[:max_feedback] if fb else '(none)'}\n")  # fmt: skip


def signature_codes(ds: str, recs: list[dict]) -> tuple[list[list[str]], list[dict]]:
    from glitchmap.signatures import compile_predicate, record_view

    sigs, seen = [], set()
    for node in ("g5", "g5r"):
        res = json.loads((HERE / "data" / "g5" / node / ds / "result.json").read_text(encoding="utf-8"))
        for s in res["signatures"]:
            if s.get("certified") and s["expr"] not in seen:
                seen.add(s["expr"])
                sigs.append({"code": f"{node}:{s['name']}", "expr": s["expr"]})
    fns = []
    for s in sigs:
        try:
            fns.append(compile_predicate(s["expr"]))
        except Exception as e:  # noqa: BLE001 - a predicate that no longer compiles fires nowhere
            log(f"{ds}: {s['code']} does not compile: {e}")
            fns.append(None)
    out = []
    for r in recs:
        v = record_view(r)
        codes = []
        for s, f in zip(sigs, fns, strict=True):
            try:
                if f is not None and f(v):
                    codes.append(s["code"])
            except Exception:  # noqa: BLE001, S112 - an error on a record is "does not fire"
                continue
        out.append(codes)
    return out, sigs


def judge_arm(cfg, tag, ds, name, tax_path, traces):
    import xm
    from failure_taxonomy import LLMFailureJudge, load_taxonomy

    c = cfg["refctl"]
    tax = load_taxonomy(tax_path)
    fsw, dspy, bench, roles = xm.setup(ds)
    lm = xm.make_lm(dspy, f"{tag}-{ds}-{name}", model=xm.STRONG)

    def judge_text(prompt: str) -> str:
        o = lm(prompt)[0]
        return o["text"] if isinstance(o, dict) else o

    reads = []
    for k in range(c["reads"]):
        j = LLMFailureJudge(taxonomy=tax, lm=judge_text, max_workers=c["threads"], log=log)
        reads.append(j.judge(traces))
        log(f"{ds} {name}: read {k + 1}: {j.summary()}")
    return [[None if rd.get(t.trace_id) is None else [x.code for x in rd[t.trace_id]] for rd in reads] for t in traces]


def referee_of(cfg, ids, passed, reads):
    from glitchmap.referee import Rollout, referee

    c = cfg["refctl"]
    rs = [Rollout(i, p, r[0], r[1]) for i, p, r in zip(ids, passed, reads, strict=True) if None not in r]
    rep = referee(rs, max_pass_fire=c["max_pass_fire"], min_kappa=c["min_kappa"], min_fires=c["min_fires"],
                  n_boot=c["n_boot"], seed=cfg["seed"])  # fmt: skip
    codes = {k: {"fires_fail": v.fires_fail, "fires_pass": v.fires_pass, "lift": round(v.lift, 4),
                 "lift_ci": [round(x, 4) for x in v.lift_ci], "pass_fire": round(v.pass_fire, 4),
                 "kappa": None if v.kappa is None else round(v.kappa, 4),
                 "kappa_ci": None if v.kappa_ci is None else [round(x, 4) for x in v.kappa_ci],
                 "criteria": v.criteria, "certified": v.certified} for k, v in rep.codes.items()}  # fmt: skip
    pw = rep.power(n_sims=c["power_sims"], seed=cfg["seed"])
    return {"rollouts": len(rs), "n_fail": rep.n_fail, "n_pass": rep.n_pass,
            "pass_fire_any": round(rep.pass_fire_any, 4), "fail_fire_any": round(rep.fail_fire_any, 4),
            "certified": rep.certified, "codes": codes,
            "power_real_0.30_0.02_0.87": pw["p_certify_real"], "power_null": pw["p_certify_null"]}  # fmt: skip


def run_one(cfg: dict, tag: str, ds: str, out_root: Path) -> dict:
    c = cfg["refctl"]
    out = out_root / ds
    out.mkdir(parents=True, exist_ok=False)
    td = REPO / c["tax_root"] / ds
    recs = [json.loads(x) for x in (td / "adamast-traces.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    grecs = [json.loads(x) for x in (td / "glitchmap-traces.jsonl").read_text(encoding="utf-8").splitlines() if x]
    n = c.get("limit") or len(recs)
    recs, grecs = recs[:n], grecs[:n]
    assert all(str(a["problem_id"]) == str(g["input_key"]) for a, g in zip(recs, grecs, strict=True)), "misaligned"
    ids = [100 + i for i in range(len(recs))]
    passed = [float(r["metadata"]["score"]) >= 1.0 for r in recs]
    sig, sigs = signature_codes(ds, grecs)
    traces = [_Trace(r, outcome_block(g, c["max_feedback"])) for r, g in zip(recs, grecs, strict=True)]
    arms = {"a_signatures": [[s, s] for s in sig],
            "b_adamast_scored": judge_arm(cfg, tag, ds, "b", td / "adamast" / "taxonomy.json", traces),
            "c_mast_scored": judge_arm(cfg, tag, ds, "c", HERE / "data" / "mast_taxonomy.json", traces)}  # fmt: skip
    with open(out / "judgments.jsonl", "w", encoding="utf-8") as fh:
        for i in range(len(recs)):
            fh.write(json.dumps({"id": ids[i], "passed": passed[i], **{k: v[i] for k, v in arms.items()}}) + "\n")
    res = {"ds": ds, "traces": len(recs), "signatures": sigs,
           "arms": {k: referee_of(cfg, ids, passed, v) for k, v in arms.items()},
           "judge_failures": {k: [sum(1 for r in v if r[j] is None) for j in range(2)]
                              for k, v in arms.items()}}  # fmt: skip
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(report(ds, res), flush=True)
    return res


def report(ds: str, r: dict) -> str:
    s = f"{ds}: {r['traces']} traces"
    for k, a in r["arms"].items():
        s += (f"\n  {k:18s} fail {a['n_fail']} / pass {a['n_pass']}  fires on passes {a['pass_fire_any']:.0%}, on "
              f"failures {a['fail_fire_any']:.0%}  codes {len(a['codes'])}  certified {a['certified']}  "
              f"power {a['power_real_0.30_0.02_0.87']:.2f} / null {a['power_null']:.2f}")  # fmt: skip
        for code, v in sorted(a["codes"].items(), key=lambda kv: -kv[1]["lift"])[:4]:
            s += (f"\n     {code[:48]:48s} {v['fires_fail']}/{v['fires_pass']} lift {v['lift']:+.3f} {v['lift_ci']} "
                  f"pass-fire {v['pass_fire']:.1%} kappa {v['kappa']} {v['kappa_ci']}")  # fmt: skip
    return s


def analyze(cfg: dict, results: dict) -> dict:
    """Fixed decision rule (docs/SCREENS.md, R2)."""
    per = {}
    for ds in cfg["datasets"]:
        r = results.get(ds)
        if not r or "error" in r:
            return {"per_dataset": per, "verdict": "NO ANSWER", "missing": ds}
        a, b, c = (r["arms"][k]["certified"] for k in ("a_signatures", "b_adamast_scored", "c_mast_scored"))
        per[ds] = {"a": a, "b": b, "c": c, "calibrated": bool(a or b)}
    k = sum(v["calibrated"] for v in per.values())
    return {"per_dataset": per, "tasks_calibrated": k, "verdict": "CALIBRATED" if k >= 2 else "TOO STRICT"}


if __name__ == "__main__":
    print("run through ps.py (mode refctl)", file=sys.stderr)
