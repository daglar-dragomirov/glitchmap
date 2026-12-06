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
import importlib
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
sys.path.insert(0, str(HERE))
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
    if CFG.get("mode") == "gate":
        return gate_screen(ds, dspy, bench, adapter, comps, cands, sp)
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


def gate_screen(ds, dspy, bench, adapter, comps, cands, sp) -> dict:
    """G2: is a failure-driven proposal written from STABLE failures worth more than one written from flaky ones?

    Proposer-agnostic question (GEPA's reflective proposer is the instance here). Per mutation (parent P, minibatch B
    of 3 training items, re-drawn while all pass):
      s1 = P on B (the evidence)             conf = glitchmap.failmap.confirm_failures(s1, re-run P on the failed items)
      s2 = P on B again (the null child)     child = plain proposal from P's traces on B
      c1, c2 = child on B, twice             gate (GEPA): sum(child on B) > sum(s1)
    Parents and every child that passes the plain gate are scored on the same screen rows (PARETO, DEV untouched).
    """
    from glitchmap.failmap import confirm_failures

    train = [bench.example(r) for r in sp["train"]]
    screen_rows = sp["val"][: CFG["screen_items"]]
    rng0 = random.Random(CFG["seed"])
    parents = sorted(rng0.sample(range(len(cands)), min(CFG["parents"], len(cands))))
    out = OUT / ds
    out.mkdir(parents=True, exist_ok=True)

    def scores_of(batch, cand, capture=False):
        eb = adapter.evaluate(batch, cand, capture_traces=capture)
        return eb, [float(s) for s in eb.scores]

    def mutations_of(p: int) -> list[dict]:
        rng = random.Random(f"{CFG['seed']}|{ds}|{p}")
        cand, res = cands[p], []
        for r in range(CFG["minibatches"]):
            comp = comps[(p + r) % len(comps)]
            for _ in range(8):
                batch = rng.sample(train, 3)
                eb, s1 = scores_of(batch, cand, capture=True)
                if any(s < 1.0 for s in s1):
                    break
            conf = confirm_failures(
                dict(enumerate(s1)), lambda js: dict(zip(js, scores_of([batch[j] for j in js], cand)[1], strict=True))
            )
            _, s2 = scores_of(batch, cand)
            rd = adapter.make_reflective_dataset(cand, eb, [comp])
            new, failed = {}, True
            for _attempt in range(3):
                try:
                    new = adapter.propose_new_texts(cand, rd, [comp])
                    failed = False
                    break
                except Exception as e:
                    log(f"{ds} proposal failed ({_attempt + 1}/3): {type(e).__name__}: {str(e)[:120]}")
            child = {**cand, comp: new.get(comp, cand[comp])}
            _, c1 = scores_of(batch, child)
            _, c2 = scores_of(batch, child)
            m = {
                "parent": p,
                "minibatch": r,
                "component": comp,
                "instruction": child[comp],
                "proposal_failed": failed,
                "s1": s1,
                "s2": s2,
                "c1": c1,
                "c2": c2,
                "failed": list(conf.failed),
                "stable": list(conf.stable),
                "flaky": list(conf.flaky),
                "rerun": {str(k): v for k, v in conf.rerun_scores.items()},
                "confirmed": conf.confirmed,
            }
            log(f"{ds} p{p} b{r}: s1 {s1} rerun {m['rerun']} s2 {s2} c1 {c1} c2 {c2}")
            res.append(m)
        return res

    with ThreadPoolExecutor(CFG.get("parallel_parents", 4)) as pool:
        muts = [m for ms in pool.map(mutations_of, parents) for m in ms]
    (out / "mutations.json").write_text(json.dumps(muts, indent=1, default=str))

    progs = {f"P{p}": cands[p] for p in parents}
    for i, m in enumerate(muts):
        if not m["proposal_failed"] and sum(m["c1"]) > sum(m["s1"]):
            progs[f"M{i}"] = {**cands[m["parent"]], m["component"]: m["instruction"]}
    scores: dict[str, dict] = {}
    lock = threading.Lock()

    def run(key):
        s = xm.evaluate(dspy, bench, adapter.build_program(progs[key]), screen_rows, CFG["threads"])
        with lock:
            scores[key] = s

    with ThreadPoolExecutor(CFG["parallel_programs"]) as pool:
        list(pool.map(run, sorted(progs)))
    (out / "scores.json").write_text(json.dumps(scores))
    res = gate_analysis(muts, scores, len(screen_rows))
    (out / "result.json").write_text(json.dumps(res, indent=1))
    return res


def gate_analysis(muts: list[dict], scores: dict, n_screen: int) -> dict:
    """Fixed decision rule (docs/SCREENS.md, G2): adopt the stable-failure gate iff, pooled over datasets, plain-gate
    passers with confirmed failures gain >= 2.0 pp more on the screen rows than passers without (90 % bootstrap lower
    bound > 0) AND the null pass rate under confirmation is <= half the plain null rate. Only the second -> keep it as
    a cost saver iff it removes >= 20 % of validations and the passers' mean gain does not drop by > 0.5 pp."""

    def mean(k):
        return sum(scores[k].values()) / len(scores[k])

    def rate(xs):
        return round(sum(xs) / len(xs), 4) if xs else None

    ok = [m for m in muts if not m["proposal_failed"]]
    null_plain = [sum(m["s2"]) > sum(m["s1"]) for m in muts]
    null_conf = [m["confirmed"] and sum(m["s2"]) > sum(m["s1"]) for m in muts]
    real_plain = [sum(m["c1"]) > sum(m["s1"]) for m in ok]
    real_conf = [m["confirmed"] and sum(m["c1"]) > sum(m["s1"]) for m in ok]
    passers = []
    for i, m in enumerate(muts):
        if f"M{i}" in scores:
            passers.append(
                {
                    "gain": mean(f"M{i}") - mean(f"P{m['parent']}"),
                    "confirmed": m["confirmed"],
                    "child_repeat_pass": sum(m["c2"]) > sum(m["s1"]),
                }
            )
    gc = [x["gain"] for x in passers if x["confirmed"]]
    gu = [x["gain"] for x in passers if not x["confirmed"]]
    res = {
        "n_mutations": len(muts),
        "n_proposals": len(ok),
        "n_screen": n_screen,
        "failed_items": sum(len(m["failed"]) for m in muts),
        "stable_items": sum(len(m["stable"]) for m in muts),
        "confirmed_minibatches": rate([m["confirmed"] for m in muts]),
        "null_pass_plain": rate(null_plain),
        "null_pass_confirmed": rate(null_conf),
        "real_pass_plain": rate(real_plain),
        "real_pass_confirmed": rate(real_conf),
        "passers": passers,
        "gain_confirmed_pp": round(100 * sum(gc) / len(gc), 2) if gc else None,
        "gain_unconfirmed_pp": round(100 * sum(gu) / len(gu), 2) if gu else None,
        "gain_all_passers_pp": round(100 * sum(gc + gu) / len(gc + gu), 2) if gc + gu else None,
        "n_confirmed_passers": len(gc),
        "n_unconfirmed_passers": len(gu),
    }
    return res


def gate_pooled(results: dict) -> dict:
    rows = [p for r in results.values() for p in r.get("passers", [])]
    gc = [p["gain"] for p in rows if p["confirmed"]]
    gu = [p["gain"] for p in rows if not p["confirmed"]]
    out: dict = {"n_confirmed": len(gc), "n_unconfirmed": len(gu)}
    if len(gc) >= 3 and len(gu) >= 3:
        rng = random.Random(0)
        bs = sorted(
            sum(rng.choice(gc) for _ in gc) / len(gc) - sum(rng.choice(gu) for _ in gu) / len(gu) for _ in range(10000)
        )
        d = sum(gc) / len(gc) - sum(gu) / len(gu)
        out |= {
            "diff_pp": round(100 * d, 2),
            "lb90_pp": round(100 * bs[1000], 2),
            "ci95_pp": [round(100 * bs[250], 2), round(100 * bs[9749], 2)],
        }

    def pooled_rate(key, n_key):
        num = sum((r.get(key) or 0) * r.get(n_key, 0) for r in results.values())
        den = sum(r.get(n_key, 0) for r in results.values())
        return num / den if den else None

    out["null_pass_plain"] = pooled_rate("null_pass_plain", "n_mutations")
    out["null_pass_confirmed"] = pooled_rate("null_pass_confirmed", "n_mutations")
    out["real_pass_plain"] = pooled_rate("real_pass_plain", "n_proposals")
    out["real_pass_confirmed"] = pooled_rate("real_pass_confirmed", "n_proposals")
    allg = gc + gu
    out["gain_all_pp"] = round(100 * sum(allg) / len(allg), 2) if allg else None
    out["gain_confirmed_pp"] = round(100 * sum(gc) / len(gc), 2) if gc else None
    primary = (out.get("diff_pp") or -99) >= 2.0 and (out.get("lb90_pp") or -99) > 0
    halved = (out["null_pass_plain"] or 0) > 0 and out["null_pass_confirmed"] <= 0.5 * out["null_pass_plain"]
    removed = 1 - out["real_pass_confirmed"] / out["real_pass_plain"] if out["real_pass_plain"] else 0
    saver = removed >= 0.20 and gc and allg and (sum(gc) / len(gc)) >= (sum(allg) / len(allg)) - 0.005
    out["validations_removed"] = round(removed, 4)
    out["verdict"] = (
        "ADOPT (better proposals and halved null)"
        if primary and halved
        else "COST SAVER (null halved, gain kept)"
        if halved and saver
        else "REJECT"
    )
    return out


def main_loop():
    """mode "loop" (G3, GEPA; loop.py) or "mipro" (G4u, MIPROv2; mipro_loop.py): one subprocess per (dataset, arm),
    each a whole optimizer run."""
    import importlib
    import subprocess

    mode = CFG["mode"]
    loop = importlib.import_module("loop" if mode == "loop" else "mipro_loop")
    t0 = time.time()
    root = Path(f"runs/{mode}")
    jobs = [(ds, arm) for ds in CFG["datasets"] for arm in CFG["arms_loop"]]
    # a repair child reuses a parent run's finished (dataset, arm) results: "reuse": {"hotpot/map": "<run dir>"}
    reuse = CFG.get("reuse", {})
    for ds, arm in jobs:
        src = reuse.get(f"{ds}/{arm}")
        if src:
            import shutil

            dst = root / ds / arm
            dst.mkdir(parents=True, exist_ok=True)
            for f in Path(src).glob("*.json"):
                shutil.copy2(f, dst / f.name)
            log(f"{ds}/{arm}: reused from {src}")
    procs = {j: subprocess.Popen([sys.executable, __file__, f"{mode}:{j[0]}:{j[1]}"])
             for j in jobs if f"{j[0]}/{j[1]}" not in reuse}  # fmt: skip
    codes = {j: p.wait() for j, p in procs.items()}
    results = {}
    for j in jobs:
        f = root / j[0] / j[1] / "result.json"
        results[j] = json.loads(f.read_text()) if f.exists() else {"error": f"exit {codes.get(j, 'reuse missing')}"}
    verdict = loop.analyze(CFG, results)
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
        "results": {f"{d}/{a}": r for (d, a), r in results.items()},
        "analysis": verdict,
        "cost_usd": round(sum(by_tag.values()), 4),
        "cost_by_tag": {k: round(v, 4) for k, v in by_tag.items()},
        "wall_s": round(time.time() - t0),
        "code": {"orx_run": Path.cwd().parent.name, "node": CFG["node"]},
        "config_sha256": hashlib.sha256(CFG_TEXT.encode()).hexdigest(),
    }
    Path("summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print("=== GLITCHMAP SCREEN RESULT ===")
    print(f"node {CFG['node']}  orx run {summary['code']['orx_run']}  config {summary['config_sha256'][:12]}")
    for (d, a), r in results.items():
        if "error" in r:
            print(f"{d}/{a}: {r['error']}")
            continue
        if mode == "mipro":
            print(
                f"{d}/{a}: trials {r['trials']} full evals {r['full_evals']} val rows read {r['val_rows_read']}  "
                f"default {r['default_full']} val best {r['val_best']}  objective mae {r['mae_pp']} pp "
                f"bias {r['bias_pp']} pp  DEV {r['dev']}"
            )
            continue
        extra = (
            f" rows/later cand {r['rows_per_later_candidate']}  audit rmse {r['audit']['rmse_pp']} pp  "
            f"returned in real top3 {r['audit']['returned_in_real_top3']}  calls+c3 {r['calls_with_c3']}"
            if a == "map"
            else ""
        )
        print(
            f"{d}/{a}: budget {r['budget']} calls {r['metric_calls']} candidates {r['candidates']} "
            f"validated/1000 calls {r['validated_per_1000_calls']}  val {r['val_best']}  DEV {r['dev']}{extra}"
        )
    print(f"analysis: {json.dumps(verdict)}")
    print(f"cost ${summary['cost_usd']}  wall {summary['wall_s'] / 60:.1f} min")
    print("=== END ===")


MODULES = {
    "repair": "repair",
    "carried": "carried_loop",
    "sampler": "sampler_loop",
    "audit": "audit",
    "cleansel": "cleansel",
    "fatejudge": "fatejudge",
    "fatetools": "fatetools",
    "refctl": "refctl",
    "reread": "rereadpanel",
    "judgestr": "judgestrength",
    "legibility": "legibility",
    "optreread": "optpanel",
}


def main_per_dataset():
    """modes in MODULES (P1 repair.py, P2 carried_loop.py, P5 sampler_loop.py, A1 audit.py): one subprocess per
    dataset."""
    import subprocess

    mode = CFG["mode"]
    mod = importlib.import_module(MODULES[mode])
    t0 = time.time()
    root = Path(f"runs/{mode}")
    # a task may need its own venv (BFCL: bfcl_eval); node.json "python": {ds: interpreter}
    py = CFG.get("python", {})
    procs = {ds: subprocess.Popen([py.get(ds, sys.executable), __file__, f"{mode}:{ds}"]) for ds in CFG["datasets"]}
    # Refusal guard: DSPy scores a failed model call 0.0 and goes on, so an upstream refusal (no credits, provider
    # gone) would silently turn the rest of a run into zeros. If the last `refusal_window` calls of this node through
    # the proxy are all non-200, every subprocess is stopped and the run reports the refusal instead of a result.
    window = CFG.get("refusal_window", 50)
    ledger = Path(CFG["proxy_root"]) / "ledger.jsonl"
    abort = ""
    while any(p.poll() is None for p in procs.values()):
        time.sleep(30)
        if not ledger.exists():
            continue
        with open(ledger, "rb") as fh:
            fh.seek(max(0, ledger.stat().st_size - 400_000))
            tail = [json.loads(x) for x in fh.read().decode("utf-8", "replace").splitlines()[1:] if x.strip()]
        mine = [r for r in tail if r["tag"].startswith(TAG + "-") and r["t"] >= t0]
        # only a refusal that will not pass by itself stops the run: the last `window` calls all 401/402/403 (no
        # credits, key gone), or no successful call for `stall_minutes` while calls keep failing. A 429 burst is
        # retried (by the proxy and by the client) and must not stop a run (P5a's first run, 2026-12-05).
        hard = len(mine) >= window and all(r["status"] in (401, 402, 403) for r in mine[-window:])
        ok_t = max((r["t"] for r in mine if r["status"] == 200), default=t0)
        stalled = (len(mine) >= window and all(r["status"] != 200 for r in mine[-window:])
                   and time.time() - ok_t > 60 * CFG.get("stall_minutes", 20))  # fmt: skip
        if hard or stalled:
            abort = f"upstream refused the last {window} calls (status {mine[-1]['status']}); run stopped"
            log(abort)
            for p in procs.values():
                if p.poll() is None:
                    p.terminate()
            break
    codes = {ds: p.wait() for ds, p in procs.items()}
    results = {}
    for ds in CFG["datasets"]:
        f = root / ds / "result.json"
        if abort:
            results[ds] = {"error": abort}
        else:
            results[ds] = json.loads(f.read_text()) if f.exists() else {"error": f"exit {codes[ds]}"}
    verdict = mod.analyze(CFG, results)
    by_tag: dict[str, float] = {}
    ledger = Path(CFG["proxy_root"]) / "ledger.jsonl"
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            row = json.loads(line)
            if row["tag"].startswith(TAG + "-") and row["t"] >= t0 - 5:
                by_tag[row["tag"]] = by_tag.get(row["tag"], 0.0) + (row.get("cost") or 0.0)
    summary = {"node": CFG["node"], "question": CFG["question"], "results": results, "analysis": verdict,
               "cost_usd": round(sum(by_tag.values()), 4), "cost_by_tag": {k: round(v, 4) for k, v in by_tag.items()},
               "wall_s": round(time.time() - t0), "code": {"orx_run": Path.cwd().parent.name, "node": CFG["node"]},
               "config_sha256": hashlib.sha256(CFG_TEXT.encode()).hexdigest()}  # fmt: skip
    Path("summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print("=== GLITCHMAP SCREEN RESULT ===")
    print(f"node {CFG['node']}  orx run {summary['code']['orx_run']}  config {summary['config_sha256'][:12]}")
    for ds, r in results.items():
        if "error" in r:
            print(f"{ds}: {r['error']}")
        elif hasattr(mod, "report"):
            print(mod.report(ds, r))
        else:
            print(f"{ds}: budget {r['budget']} calls {r['metric_calls']} candidates {r['candidates']} "
                  f"validated/1000 {r['validated_per_1000_calls']} (baseline {r['baseline_validated_per_1000_calls']}) "
                  f"rows/sparse cand {r['rows_per_sparse_candidate']}  seed-parent share {r['seed_parent_share']} "
                  f"(baseline {r['baseline_seed_parent_share']})  audit rmse {r['audit']['rmse_pp']} pp bias "
                  f"{r['audit']['bias_pp']}  DEV {json.dumps(r['dev'])}")  # fmt: skip
    print(f"analysis: {json.dumps(verdict)}")
    print(f"cost ${summary['cost_usd']}  wall {summary['wall_s'] / 60:.1f} min")
    print("=== END ===")


def main():
    if CFG.get("mode") == "signatures":  # G5: no GEPA, no task model; the diagnostic LM writes predicates
        import sigscreen

        sigscreen.main(CFG, TAG)
        return
    if len(sys.argv) > 1 and sys.argv[1].startswith("loop:"):
        import loop

        _, ds, arm = sys.argv[1].split(":")
        loop.run_one(CFG, TAG, ds, arm, Path("runs/loop"))
        return
    if len(sys.argv) > 1 and sys.argv[1].startswith("mipro:"):
        import mipro_loop

        _, ds, arm = sys.argv[1].split(":")
        mipro_loop.run_one(CFG, TAG, ds, arm, Path("runs/mipro"))
        return
    if len(sys.argv) > 1 and sys.argv[1].split(":")[0] in MODULES:
        mode, ds = sys.argv[1].split(":")
        mod = importlib.import_module(MODULES[mode])
        mod.run_one(CFG, TAG, ds, Path(f"runs/{mode}"))
        return
    if len(sys.argv) > 1:  # one dataset per process: dspy settings belong to the thread that configured them
        screen(sys.argv[1])
        return
    if CFG.get("mode") in ("loop", "mipro"):
        main_loop()
        return
    if CFG.get("mode") in MODULES:
        main_per_dataset()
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
    gate = CFG.get("mode") == "gate"
    if gate:
        summary["pooled"] = gate_pooled({k: v for k, v in results.items() if "error" not in v})
        Path("summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print("=== GLITCHMAP SCREEN RESULT ===")
    print(f"node {CFG['node']}  orx run {summary['code']['orx_run']}  config {summary['config_sha256'][:12]}")
    for ds, r in results.items():
        if gate:
            if "error" in r:
                print(f"{ds}: {r['error']}")
                continue
            print(
                f"{ds}: {r['n_mutations']} mutations ({r['n_proposals']} proposals), screen {r['n_screen']} PARETO "
                f"items; failed items {r['failed_items']}, stable {r['stable_items']}; confirmed minibatches "
                f"{r['confirmed_minibatches']}"
            )
            print(f"  null pass  plain {r['null_pass_plain']}  confirmed {r['null_pass_confirmed']}")
            print(f"  real pass  plain {r['real_pass_plain']}  confirmed {r['real_pass_confirmed']}")
            print(
                f"  passer gain on screen: confirmed {r['gain_confirmed_pp']} pp (n {r['n_confirmed_passers']}), "
                f"unconfirmed {r['gain_unconfirmed_pp']} pp (n {r['n_unconfirmed_passers']}), all "
                f"{r['gain_all_passers_pp']} pp"
            )
            continue
        print(f"{ds}: {r['n_mutations']} mutations x {len(CFG['arms'])} arms, screen {r['n_screen']} PARETO items")
        print(f"{ds}: {r['n_mutations']} mutations x {len(CFG['arms'])} arms, screen {r['n_screen']} PARETO items")
        for a, v in r["arms"].items():
            print(
                f"  {a:<18} gain {v['gain_pp']:+.2f} pp [{v['ci_pp'][0]:+.2f}, {v['ci_pp'][1]:+.2f}]  "
                f"improved {v['improved']} worse {v['worse']} enriched {v['enriched']}"
            )
        for k, v in r["paired"].items():
            print(f"  {k:<28} diff {v['diff_pp']:+.2f} pp [{v['ci_pp'][0]:+.2f}, {v['ci_pp'][1]:+.2f}]  n {v['n']}")
    if gate:
        print(f"pooled: {json.dumps(summary['pooled'])}")
    print(f"cost ${summary['cost_usd']}  wall {summary['wall_s'] / 60:.1f} min")
    print("=== END ===")


if __name__ == "__main__":
    main()
