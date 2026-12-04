"""A1: solvability audit. Are the validation rows no GLM candidate solves defects of the item or of the programs?

The reporter consumer of the carried task map (GLITCHMAP 2.1: `TaskMap.ceiling`). Across the saved GLM runs, some
PARETO rows are solved by fewer than 2 % of all candidates (docs/fable-20261204/out/e4_never_solved_<bench>.json:
HotpotQA 36, HoVer 21, IFBench 3). Saved GEPA states hold scores, not predictions, so a reading of those rows so far
judged the item alone. Here each row is run again, with predictions kept:
  programs  the seed program and the best candidate (full PARETO mean) of a saved GLM GEPA run on the task
  reads     `reads` per (row, program), GLM 5.3 Flash on wafer/us, temperature as in every run
  control   `control` random rows of the same validation set solved by 30-70 % of candidates, same programs and reads
Kept for every read: the item's inputs and gold, the prediction, the strict score, the metric's feedback, and a
lenient match (normalized gold contained in a normalized predicted field, or the reverse). The rows are then read and
labelled by hand (gold-format artefact / ill-posed or unscorable / genuine model failure); the labels go to
docs/SCREENS.md, not into this node.

Decision rule for the next step (fixed before the run, docs/SCREENS.md A1): if on HotpotQA at least half of the dead
rows are item defects (gold-format or ill-posed), the reporter consumer ships a defect list and the next node tests
selection on PARETO without those rows; otherwise the dead rows are treated as genuine and the ceiling stands.

Called by ps.py when node.json has "mode": "audit"; one subprocess per dataset.
"""

from __future__ import annotations

import json
import pickle
import random
import re
import string
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import xm  # experiments/xm on sys.path (ps.py puts it there)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BENCH = {"hotpot": "hotpotqa", "hover": "hover", "ifbench": "ifbench"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _program(bench, instr: dict):
    prog = bench.make_program()()
    for name, p in prog.named_predictors():
        if name in instr:
            p.signature = p.signature.with_instructions(instr[name])
    return prog


def norm(s: str) -> str:
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def lenient(gold: dict, pred: dict) -> int | None:
    """Normalized containment either way, on the predicted fields named like a gold field only (a reasoning or summary
    field often quotes the gold); None when the prediction has no such field."""
    keys = [k for k in gold if k in pred]
    if not keys:
        return None
    pairs = [(norm(gold[k]), norm(pred[k])) for k in keys]
    def match(g: str, p: str) -> bool:
        if not g or not p:
            return False
        if g in p or (len(p) >= 3 and p in g):
            return True
        gs, ps = set(g.split()), set(p.split())  # "oswald mosley" vs "oswald ernald mosley"
        return min(len(gs), len(ps)) >= 2 and (ps <= gs or gs <= ps)

    return int(any(match(g, p) for g, p in pairs))


def run_one(cfg: dict, tag: str, ds: str, out_root: Path) -> dict:
    a = cfg["audit"]
    fsw, dspy, bench, roles = xm.setup(ds)
    sp = xm.splits(roles, cfg.get("n_dev", 300))
    out = out_root / ds
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True)
    e4 = json.loads((REPO / "docs/fable-20261204/out" / f"e4_never_solved_{BENCH[ds]}.json").read_text())
    dead, rate = list(e4["rows_lt2pct"]), e4["rate"]
    assert len(rate) == len(sp["val"]), (len(rate), len(sp["val"]))
    rng = random.Random(f"{cfg['seed']}|{ds}")
    mid = [k for k, r in enumerate(rate) if 0.3 <= r <= 0.7]
    control = sorted(rng.sample(mid, min(a["control"], len(mid))))
    if cfg.get("rows_override"):  # smoke runs only
        dead, control = dead[: cfg["rows_override"]], control[:1]
    st = pickle.load(open(a["states"][ds], "rb"))
    cands, subs = st["program_candidates"], st["prog_candidate_val_subscores"]
    full = [i for i in range(len(cands)) if len(subs[i]) == len(sp["val"])]
    best = max(full, key=lambda i: sum(subs[i].values()))
    programs = {"seed": cands[0], "best": cands[best]}
    task_lm = xm.make_lm(dspy, f"{tag}-{ds}-task")
    dspy.configure(lm=task_lm)
    metric = bench.feedback_metric()
    jobs = [(k, kind, name, r) for kind, rows in (("dead", dead), ("control", control)) for k in rows
            for name in programs for r in range(a["reads"])]  # fmt: skip

    def one(job):
        k, kind, name, r = job
        row = sp["val"][k]
        ex = bench.example(row)
        rec = {"row": k, "uid": row["_uid"], "kind": kind, "program": name, "read": r, "pool_rate": rate[k]}
        with dspy.context(lm=task_lm):
            try:
                pred = _program(bench, programs[name])(**ex.inputs())
                rec["score"] = float(bench.score(ex, pred))
                try:
                    rec["feedback"] = str(metric(ex, pred).feedback)[:1500]
                except Exception as e:  # feedback is a by-product; a failure here is recorded, not fatal
                    rec["feedback"] = f"(feedback error {type(e).__name__})"
                p = {k2: v for k2, v in pred.toDict().items() if isinstance(v, (str, int, float, bool, list))}
            except Exception as e:
                rec["score"], p = 0.0, {"error": f"{type(e).__name__}: {str(e)[:300]}"}
        gold = {k2: v for k2, v in ex.labels().toDict().items()}
        rec |= {"inputs": {k2: str(v)[:3000] for k2, v in ex.inputs().toDict().items()},
                "gold": {k2: str(v)[:1000] for k2, v in gold.items()},
                "pred": {k2: str(v)[:2000] for k2, v in p.items()},
                "lenient": lenient({k2: str(v) for k2, v in gold.items()},
                                   {k2: str(v) for k2, v in p.items()})}  # fmt: skip
        return rec

    with ThreadPoolExecutor(cfg["threads"]) as pool:
        recs = list(pool.map(one, jobs))
    with open(out / "reads.jsonl", "w") as fh:
        for rec in recs:
            fh.write(json.dumps(rec, default=str) + "\n")

    def summary(kind):
        rs = [r for r in recs if r["kind"] == kind]
        rows = sorted({r["row"] for r in rs})
        solved_any = sum(1 for k in rows if any(r["score"] >= 1.0 for r in rs if r["row"] == k))
        lenient_any = sum(1 for k in rows if any(r["lenient"] for r in rs if r["row"] == k))
        return {"rows": len(rows), "reads": len(rs), "strict_pass_rate": round(sum(r["score"] >= 1.0 for r in rs)
                / max(1, len(rs)), 4), "rows_solved_in_any_read": solved_any,
                "lenient_pass_rate": round(sum(r["lenient"] or 0 for r in rs) / max(1, len(rs)), 4),
                "rows_lenient_in_any_read": lenient_any,
                "errors": sum(1 for r in rs if "error" in r["pred"])}  # fmt: skip

    res = {"ds": ds, "best_candidate": best, "programs": list(programs), "dead": summary("dead"),
           "control": summary("control")}  # fmt: skip
    (out / "result.json").write_text(json.dumps(res, indent=1))
    log(f"{ds} audit: {report(ds, res)}")
    return res


def report(ds: str, r: dict) -> str:
    dead, ctrl = json.dumps(r["dead"]), json.dumps(r["control"])
    return f"{ds}: best candidate {r['best_candidate']}  dead {dead}  control {ctrl}"


def analyze(cfg: dict, results: dict) -> dict:
    """A measurement: the verdict is the hand labelling recorded in docs/SCREENS.md (A1)."""
    ok = all(r and "error" not in r for r in results.values())
    return {"verdict": "MEASURED (labels by hand in docs/SCREENS.md)" if ok else "NO ANSWER"}


if __name__ == "__main__":
    print("run through ps.py (mode audit)", file=sys.stderr)
