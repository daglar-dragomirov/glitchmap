"""Proposal screen (PS): does an enricher make GEPA's reflective mutations better, one mutation at a time?

A full GEPA run is a long chain of mutations and selections; two runs of the same arm differ by several points (HoVer,
2026-12-01: two plain-GEPA-equivalent runs 70.3 vs 65.3 on DEV300). This screen measures the mechanism directly, with
the noise of the chain removed:

  for each parent program P (saved candidates of a finished GEPA run) and each of R reflection minibatches B
  (3 FIT items, re-drawn while all of them pass, as GEPA skips perfect minibatches):
    traces = P on B; reflective dataset = GEPA's own (DspyAdapter.make_reflective_dataset) for one component
    for each arm: the arm's enricher rewrites the reflective dataset; GEPA's own proposer (same reflection LM)
                  writes the child instruction; child = P with that component replaced
  every parent and child is scored on the same screen set S (PARETO items; DEV and TEST untouched)

  gain(arm, P, B) = score(child) - score(P);  report mean gain per arm and the paired difference to the plain arm
  (bootstrap over (P, B) pairs). Arm "plain_b" is a second plain sample: plain_b - plain is the null difference.

Everything is read from node.json (committed on the node's branch): datasets, arms, parents, minibatches, screen
size, threads, models. Data (taxonomies, GEPA candidates) are read from the Luna variant tree, read-only.
Outputs: runs/ps/<ds>/... and summary.json in the working directory, and the result block on stdout.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CFG_TEXT = (HERE / "node.json").read_text(encoding="utf-8")
CFG = json.loads(CFG_TEXT)
os.environ["XM_ROOT"] = CFG["data_root"]
os.environ["XM_PROXY"] = CFG["proxy"]
os.environ["XM_STRONG"] = CFG["diagnostic_model"]
sys.path.insert(0, str(REPO / "experiments" / "xm"))
import xm  # noqa: E402  (reads the three variables above at import)

OUT = Path("runs/ps")
TAG = f"ps-{CFG['node']}"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def boot(vals: list[float], n: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    point = sum(vals) / len(vals)
    rng = random.Random(seed)
    bs = sorted(sum(vals[rng.randrange(len(vals))] for _ in vals) / len(vals) for _ in range(n))
    return point, bs[int(0.025 * n)], bs[int(0.975 * n) - 1]


def make_enricher(arm: dict, ds: str, dspy, names, fb):
    """None for the plain arms; otherwise a callable with gepa's reflective_dataset_enricher signature."""
    from glitchmap.integrations.gepa import segment_dspy_batch

    kind = arm["kind"]
    if kind == "plain":
        return None
    if kind == "adamast":
        from failure_taxonomy import LLMFailureJudge, TaxonomyFeedbackEnricher, load_taxonomy

        judge_lm = xm.make_lm(dspy, f"{TAG}-{ds}-{arm['name']}-judge", model=xm.STRONG)
        tax = load_taxonomy(xm.XM / "tax" / ds / "adamast" / "taxonomy.json")

        def judge_text(prompt: str) -> str:
            out = judge_lm(prompt)[0]
            return out["text"] if isinstance(out, dict) else out

        inner = TaxonomyFeedbackEnricher(judge=LLMFailureJudge(taxonomy=tax, lm=judge_text, max_workers=3), log=log)

        def enrich(**kw):
            kw["eval_batch"] = segment_dspy_batch(kw["eval_batch"], names)
            return inner(**kw)

        return enrich
    if kind == "glitchmap":
        from glitchmap import Config, Glitchmap, OpenRouterLLM, Taxonomy
        from glitchmap.integrations.gepa import GlitchmapEnricher

        os.environ["OPENROUTER_API_KEY"] = "proxy"
        llm = OpenRouterLLM(
            xm.STRONG,
            provider=None,
            base_url=f"{xm.PROXY}/t/{TAG}-{ds}-{arm['name']}-judge/v1",
            temperature=0.0,
            max_tokens=16384,
        )
        gm = Glitchmap(
            llm,
            task=ds,
            taxonomy=Taxonomy.load(xm.XM / "tax" / ds / "glitchmap-taxonomy.json"),
            config=Config(max_workers=3, **arm.get("config", {})),
        )
        return GlitchmapEnricher(
            gm,
            observe=False,
            log=log,
            preprocess=lambda b: segment_dspy_batch(b, names, feedback=fb),
            **arm.get("enricher", {}),
        )
    raise SystemExit(f"unknown arm kind {kind}")


def screen(ds: str) -> dict:
    fsw, dspy, bench, roles = xm.setup(ds)
    from dspy.teleprompt.gepa.gepa_utils import DspyAdapter

    sp = xm.splits(roles, 300)
    task_lm = xm.make_lm(dspy, f"{TAG}-{ds}-task")
    # reflection LM: the diagnostic model (default) or the task model ("reflection_model": "task"; the proxy routes a
    # *-reflect tag to the diagnostic model, so the task-model reflection gets its own tag)
    if CFG.get("reflection_model", "diagnostic") == "task":
        refl_lm = xm.make_lm(dspy, f"{TAG}-{ds}-reflect_task")
    else:
        refl_lm = xm.make_lm(dspy, f"{TAG}-{ds}-reflect", model=xm.STRONG)
    dspy.configure(lm=task_lm)
    student = bench.make_program()()
    names, fb = xm.names_map(bench), xm.feedback_fn(bench)
    metric = bench.feedback_metric()

    def feedback_fn_creator(pred_name, predictor):  # as dspy.GEPA.compile builds it
        def feedback_fn(predictor_output, predictor_inputs, module_inputs, module_outputs, captured_trace):
            o = metric(
                module_inputs,
                module_outputs,
                captured_trace,
                pred_name,
                [(predictor, predictor_inputs, predictor_output)],
            )
            if hasattr(o, "feedback"):
                if o["feedback"] is None:
                    o["feedback"] = f"This trajectory got a score of {o['score']}."
                return o
            return dict(score=o, feedback=f"This trajectory got a score of {o}.")

        return feedback_fn

    preds = list(student.named_predictors())
    adapter = DspyAdapter(
        student_module=student,
        metric_fn=metric,
        feedback_map={k: feedback_fn_creator(k, v) for k, v in preds},
        failure_score=0.0,
        num_threads=CFG["threads"],
        rng=random.Random(0),
        reflection_lm=refl_lm,
        reflection_minibatch_size=3,
    )
    comps = [k for k, _ in preds]
    cands = json.loads((xm.XM / "runs" / ds / "gepa-s0" / "gepa" / "candidates.json").read_text())
    rng = random.Random(CFG["seed"])
    parents = sorted(rng.sample(range(len(cands)), min(CFG["parents"], len(cands))))
    train = [bench.example(r) for r in sp["train"]]
    screen_rows = sp["val"][: CFG["screen_items"]]
    arms = CFG["arms"]
    enrichers = {a["name"]: make_enricher(a, ds, dspy, names, fb) for a in arms}
    out = OUT / ds
    out.mkdir(parents=True, exist_ok=True)

    # (1) mutations: sequential over (parent, minibatch) as in GEPA; arms of one mutation share the same traces
    muts = []
    for p in parents:
        cand = cands[p]
        for r in range(CFG["minibatches"]):
            comp = comps[(p + r) % len(comps)]
            for _ in range(8):
                batch = rng.sample(train, 3)
                eb = adapter.evaluate(batch, cand, capture_traces=True)
                if any(s < 1.0 for s in eb.scores):
                    break
            rd = adapter.make_reflective_dataset(cand, eb, [comp])
            m = {"parent": p, "minibatch": r, "component": comp, "minibatch_scores": list(eb.scores), "children": {}}
            for a in arms:
                enr = enrichers[a["name"]]
                # "target": the enricher picks the component (its planned mode's), else GEPA's round-robin choice
                ca = (enr.choose_component(eb, comps) or comp) if (a.get("target") and enr is not None) else comp
                rd_a = rd if ca == comp else adapter.make_reflective_dataset(cand, eb, [ca])
                rda = copy.deepcopy(rd_a)
                if enr is not None:
                    try:
                        rda = enr(candidate=cand, eval_batch=eb, components_to_update=[ca], reflective_dataset=rda)
                    except Exception as e:  # an enricher failure leaves the plain dataset, as in the GEPA hook
                        log(f"{ds} {a['name']} enricher failed: {type(e).__name__}: {e}")
                new, failed = {}, True
                for _attempt in range(3):  # GEPA skips a mutation whose proposal fails; we retry, then count it as none
                    try:
                        new = adapter.propose_new_texts(cand, rda, [ca])
                        failed = False
                        break
                    except Exception as e:
                        log(f"{ds} {a['name']} proposal failed ({_attempt + 1}/3): {type(e).__name__}: {str(e)[:120]}")
                m["children"][a["name"]] = {
                    "component": ca,
                    "instruction": new.get(ca, cand[ca]),
                    "enriched": ca != comp or json.dumps(rda, default=str) != json.dumps(rd, default=str),
                    "retargeted": ca != comp,
                    "proposal_failed": failed,
                }
            muts.append(m)
            log(f"{ds} mutation p{p} b{r} {comp}: minibatch {m['minibatch_scores']}")
    (out / "mutations.json").write_text(json.dumps(muts, indent=1, default=str))

    # (2) score every distinct program on the screen set
    progs: dict[str, dict] = {}
    for p in parents:
        progs[f"P{p}"] = cands[p]
    for i, m in enumerate(muts):
        for a, ch in m["children"].items():
            progs[f"M{i}:{a}"] = {**cands[m["parent"]], ch.get("component", m["component"]): ch["instruction"]}
    scores: dict[str, dict] = {}
    lock = threading.Lock()

    def run(key):
        s = xm.evaluate(dspy, bench, adapter.build_program(progs[key]), screen_rows, CFG["threads"])
        with lock:
            scores[key] = s

    with ThreadPoolExecutor(CFG["parallel_programs"]) as pool:
        list(pool.map(run, sorted(progs)))
    (out / "scores.json").write_text(json.dumps(scores))

    def mean(k):
        return sum(scores[k].values()) / len(scores[k])

    res: dict = {"n_mutations": len(muts), "n_screen": len(screen_rows), "parents": parents, "arms": {}, "paired": {}}
    gains: dict[str, list[float]] = {}
    for a in arms:
        g = [mean(f"M{i}:{a['name']}") - mean(f"P{m['parent']}") for i, m in enumerate(muts)]
        gains[a["name"]] = g
        pt, lo, hi = boot(g)
        res["arms"][a["name"]] = {
            "gain_pp": round(100 * pt, 2),
            "ci_pp": [round(100 * lo, 2), round(100 * hi, 2)],
            "improved": sum(x > 0 for x in g),
            "worse": sum(x < 0 for x in g),
            "enriched": sum(m["children"][a["name"]]["enriched"] for m in muts),
            "retargeted": sum(m["children"][a["name"]].get("retargeted", False) for m in muts),
        }
    for a in arms:
        if a["name"] != "plain":
            d = [x - y for x, y in zip(gains[a["name"]], gains["plain"], strict=True)]
            pt, lo, hi = boot(d)
            res["paired"][f"{a['name']}-plain"] = {
                "diff_pp": round(100 * pt, 2),
                "ci_pp": [round(100 * lo, 2), round(100 * hi, 2)],
                "n": len(d),
            }
            # only where the arm changed the reflective dataset (elsewhere it is one more plain sample)
            de = [x for x, m in zip(d, muts, strict=True) if m["children"][a["name"]]["enriched"]]
            if len(de) >= 3:
                pt, lo, hi = boot(de)
                res["paired"][f"{a['name']}-plain|enriched"] = {
                    "diff_pp": round(100 * pt, 2),
                    "ci_pp": [round(100 * lo, 2), round(100 * hi, 2)],
                    "n": len(de),
                }
    (out / "result.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    if len(sys.argv) > 1:  # one dataset per process: dspy settings belong to the thread that configured them
        screen(sys.argv[1])
        return
    import subprocess

    t0 = time.time()
    procs = {ds: subprocess.Popen([sys.executable, __file__, ds]) for ds in CFG["datasets"]}
    codes = {ds: p.wait() for ds, p in procs.items()}
    results = {}
    for ds in CFG["datasets"]:
        f = OUT / ds / "result.json"
        results[ds] = (
            json.loads(f.read_text())
            if f.exists()
            else {"error": f"exit {codes[ds]}", "arms": {}, "paired": {}, "n_mutations": 0, "n_screen": 0}
        )
    spent = None
    try:
        import httpx

        spent = {k: round(v, 4) for k, v in httpx.get(CFG["proxy"], timeout=10).json().items() if k == "spent_usd"}
    except Exception:
        pass
    by_tag: dict[str, float] = {}
    ledger = Path(CFG["proxy_root"]) / "ledger.jsonl"
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            row = json.loads(line)
            if row["tag"].startswith(TAG + "-") and row["t"] >= t0 - 5:
                by_tag[row["tag"]] = by_tag.get(row["tag"], 0.0) + (row.get("cost") or 0.0)
    summary = {
        "node": CFG["node"],
        "question": CFG["question"],
        "results": results,
        "cost_usd": round(sum(by_tag.values()), 4),
        "cost_by_tag": {k: round(v, 4) for k, v in by_tag.items()},
        "proxy": spent,
        "wall_s": round(time.time() - t0),
        "code": {"orx_run": Path.cwd().parent.name, "node": CFG["node"]},  # orx records the commit of the run
        "config_sha256": hashlib.sha256(CFG_TEXT.encode()).hexdigest(),
    }
    Path("summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print("=== GLITCHMAP SCREEN RESULT ===")
    print(f"node {CFG['node']}  orx run {summary['code']['orx_run']}  config {summary['config_sha256'][:12]}")
    for ds, r in results.items():
        print(f"{ds}: {r['n_mutations']} mutations x {len(CFG['arms'])} arms, screen {r['n_screen']} PARETO items")
        for a, v in r["arms"].items():
            print(
                f"  {a:<18} gain {v['gain_pp']:+.2f} pp [{v['ci_pp'][0]:+.2f}, {v['ci_pp'][1]:+.2f}]  "
                f"improved {v['improved']} worse {v['worse']} enriched {v['enriched']}"
            )
        for k, v in r["paired"].items():
            print(f"  {k:<28} diff {v['diff_pp']:+.2f} pp [{v['ci_pp'][0]:+.2f}, {v['ci_pp'][1]:+.2f}]  n {v['n']}")
    print(f"cost ${summary['cost_usd']}  wall {summary['wall_s'] / 60:.1f} min")
    print("=== END ===")


if __name__ == "__main__":
    main()
