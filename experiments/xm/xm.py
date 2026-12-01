"""GEPA vs GEPA + AdaMAST vs GEPA + GLITCHMAP on HotpotQA, IFBench, HoVer (RIDER-4D's GLM stand).

Runs inside RIDER's read-only venv (`.external/fieldsuite-venv-v2`, dspy 3.4.1) with an overlay on PYTHONPATH:
gepa main (the official `reflective_dataset_enricher` hook, commit 3d081d54, unreleased), the GEPA team's
`failure_taxonomy` package (companion repo, pinned), and glitchmap. Benchmarks, programs, metrics and feedback
functions are RIDER's (imported from `src/rider4d/fieldsuite_worker_v95.py`, read-only). Every model call goes
through the budget proxy (proxy.py), which pins GLM 5.3 Flash to open-inference/fp4 and stops everything at the cap.

  xm.py harvest  --ds hotpot                 base program on TAX items -> traces for both taxonomies
  xm.py tax-glitchmap --ds hotpot            induce on TAX[:half], certify on TAX[half:]
  xm.py tax-adamast   --ds hotpot            stock `adamast generate` in its own venv (official, unchanged)
  xm.py base     --ds hotpot                 unoptimized program on DEV
  xm.py reeval   --ds hotpot                 RIDER's saved GEPA program, DEV300 through open-inference
  xm.py run      --ds hotpot --arm adamast|glitchmap   (budget/seed/valset = the RIDER anchor)

Conditions = RIDER-4D's official GEPA anchors (R162 HotpotQA, R168 HoVer, R166 IFBench; seed 0): train = FIT,
GEPA valset (selection) = PARETO (300), budget = the anchor contract's max_metric_calls, reflection minibatch 3,
Pareto selection, no merge, skip perfect scores; report = DEV300. Taxonomy traces = PARETO[100:300] (base program,
inside the valset as in the GEPA team's post). TEST is never opened. Bare GEPA is not re-optimized: the anchors'
best programs are re-evaluated on DEV300 through open-inference (`xm.py reeval`), because the anchors ran on
GMICloud and runs are never compared across providers.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

INFRA = Path("/root/glitchmap-xm")  # venvs, overlays, checkouts
# data root (taxonomies, runs, STOP); XM_ROOT gives a variant its own tree next to the original run
XM = Path(os.environ.get("XM_ROOT", str(INFRA)))
RIDER = Path("/root/projects/rider-4d")
PROXY = os.environ.get("XM_PROXY", "http://127.0.0.1:8790")
BM25 = "http://127.0.0.1:8792"
MODEL = "z-ai/glm-5.3-flash"
# the model of the diagnostic roles (reflection, judges, taxonomy building); the proxy routes by tag, this name is
# only what the clients ask for and what results record
STRONG = os.environ.get("XM_STRONG", MODEL)
CONTRACTS = {
    "hotpot": "fieldsuite-v2-glm-hotpotqa-gepa-s0-r162-v1.json",
    "hover": "fieldsuite-v2-glm-hover-gepa-s0-r168-v1.json",
    "ifbench": "fieldsuite-v2-glm-ifbench-gepa-s0-r166-v1.json",
}
N_VAL, N_TAX = 100, 200
ANCHORS = {  # RIDER-4D official dspy.GEPA runs (GMICloud fp8), seed 0, DEV300
    "hotpot": "c7c453ef-976b-49e0-bfd1-4c8d351a613f/repo/runs/fieldsuite-glm-hotpotqa-gepa-s0-r162",
    "hover": "f88c5ec1-3156-43c1-9ea8-ff218dacacda/repo/runs/fieldsuite-glm-hover-gepa-s0-r168",
    # R166's program (best_idx 6); its DEV evaluation lives in the repair run, which re-read the same program
    "ifbench": "5f61030c-6e29-4550-b76d-86c236ec4da5/repo/runs/fieldsuite-glm-ifbench-gepa-s0-r166-repair",
}
LOCAL_RUNS = Path("/root/.local/share/openresearch/local-runs")


def code_version() -> dict:
    here = Path(__file__).resolve().parents[2]

    def git(*args):
        return subprocess.run(["git", "-C", str(here), *args], capture_output=True, text=True).stdout.strip()
    return {"checkout": str(here), "branch": git("rev-parse", "--abbrev-ref", "HEAD"), "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain"))}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_fsw():
    spec = importlib.util.spec_from_file_location("fsw95", RIDER / "src/rider4d/fieldsuite_worker_v95.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def contract(ds: str) -> dict:
    c = json.loads((RIDER / "configs/operational" / CONTRACTS[ds]).read_text())
    if ds in ("hotpot", "hover"):
        code = (RIDER / "scripts/bm25_server_v1.py").read_bytes().replace(b"\r\n", b"\n")
        c["benchmark"]["retrieval_server"] = {"url": BM25, "code_sha256": hashlib.sha256(code).hexdigest()}
    return c


def setup(ds: str):
    import dspy

    dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)
    fsw = load_fsw()
    # the artifact modules memoize search in a diskcache inside RIDER's source tree: give them a no-op cache and
    # keep dspy's own (already imported) diskcache untouched
    real = sys.modules.get("diskcache")
    fake = types.ModuleType("diskcache")

    class Cache:
        def __init__(self, *a, **k):
            pass

        def memoize(self, *a, **k):
            return lambda f: f

    fake.Cache = Cache
    sys.modules["diskcache"] = fake
    try:
        dspy_, bench, roles = fsw.setup(contract(ds))
    finally:
        if real is not None:
            sys.modules["diskcache"] = real
    return fsw, dspy, bench, roles


def make_lm(dspy, tag: str, max_tokens: int = 16384, model: str = MODEL):
    if model != MODEL:
        # a diagnostic model behind the proxy (which routes the tag to it): an opaque client-side name, because litellm
        # refuses GLM's sampling settings for model names it knows as reasoning models (gpt-6-luna), and the model's
        # own default sampling
        return dspy.LM("openai/diagnostic-model", api_base=f"{PROXY}/t/{tag}/v1", api_key="proxy", cache=False,
                       max_tokens=max_tokens, num_retries=8)
    return dspy.LM(f"openai/{model}", api_base=f"{PROXY}/t/{tag}/v1", api_key="proxy", cache=False,
                   temperature=0.6, top_p=0.95, max_tokens=max_tokens, num_retries=8, extra_body={"top_k": 20})


def names_map(bench) -> dict:
    prog = bench.make_program()()
    m = {}
    for name, p in prog.named_predictors():
        key = (tuple(p.signature.input_fields), tuple(p.signature.output_fields))
        assert key not in m, f"ambiguous predictor signature {key}"
        m[key] = name
    return m


def splits(roles, n_dev: int):
    return {"train": roles["FIT"], "val": roles["PARETO"], "tax": roles["PARETO"][N_VAL:N_VAL + N_TAX],
            "dev": roles["DEV"][:n_dev]}


def feedback_fn(bench):
    metric = bench.feedback_metric()

    def fb(ex, pred):
        return str(metric(ex, pred).feedback)
    return fb


def run_capture(dspy, program, ex):
    """One run with the DSPy trace captured (as gepa's DspyAdapter does)."""
    with dspy.context(trace=[]):
        try:
            pred = program(**ex.inputs())
        except Exception as e:  # scored 0 like gepa's failure_score
            pred = dspy.Prediction(error=f"{type(e).__name__}: {e}"[:300])
        trace = list(dspy.settings.trace)
    return pred, trace


def evaluate(dspy, bench, program, rows, threads: int):
    def one(row):
        ex = bench.example(row)
        try:
            pred = program(**ex.inputs())
            return row["_uid"], float(bench.score(ex, pred))
        except Exception:
            return row["_uid"], 0.0
    with ThreadPoolExecutor(threads) as pool:
        return dict(pool.map(one, rows))


# ------------------------------------------------------------------------------------------------ stages

def cmd_harvest(a):
    fsw, dspy, bench, roles = setup(a.ds)
    from glitchmap.integrations.gepa import segment_dspy_batch, trajectory_to_trace

    from failure_taxonomy import harvest_traces, write_generation_traces
    dspy.configure(lm=make_lm(dspy, f"{a.ds}-harvest-task"))
    rows = splits(roles, a.n_dev)["tax"]
    program = bench.make_program()()
    names, fb = names_map(bench), feedback_fn(bench)

    def one(row):
        ex = bench.example(row)
        pred, trace = run_capture(dspy, program, ex)
        try:
            s = float(bench.score(ex, pred))
        except Exception:
            s = 0.0
        return ex, pred, trace, s
    with ThreadPoolExecutor(a.threads) as pool:
        res = list(pool.map(one, rows))
    batch = SimpleNamespace(trajectories=[{"example": ex, "prediction": p, "trace": t} for ex, p, t, _ in res],
                            scores=[s for *_, s in res])
    seg = segment_dspy_batch(batch, names, feedback=fb)
    out = XM / "tax" / a.ds
    out.mkdir(parents=True, exist_ok=True)
    seg_traces = harvest_traces(seg, tasks=[r["inputs"] for r in seg.trajectories])
    write_generation_traces(seg_traces, out / "adamast-traces.jsonl")
    gm = []
    for i, (rec, s, (ex, *_)) in enumerate(zip(seg.trajectories, seg.scores, res, strict=True)):
        t = trajectory_to_trace(rec, i, s)
        t.task = a.ds
        if a.ds == "hotpot":
            t.gold = str(ex.answer)
        gm.append(t.model_dump_json())
    (out / "glitchmap-traces.jsonl").write_text("\n".join(gm))
    log(f"harvest {a.ds}: {len(res)} traces, pass rate {sum(s >= 1.0 for *_, s in res) / len(res):.3f}")


def cmd_tax_glitchmap(a):
    from glitchmap import Config, Glitchmap, OpenRouterLLM, Trace

    os.environ["OPENROUTER_API_KEY"] = "proxy"
    tr = [Trace.model_validate_json(x) for x in (XM / "tax" / a.ds / "glitchmap-traces.jsonl").read_text().splitlines()]
    half = 80  # induce on 80 traces, certify on the other 120
    llm = OpenRouterLLM(STRONG, provider=None, base_url=f"{PROXY}/t/{a.ds}-gmfit/v1", temperature=0.0, max_tokens=16384)
    desc = {"hotpot": "multi-hop question answering over Wikipedia abstracts (retrieve, summarize, answer)",
            "hover": "multi-hop claim verification: retrieve all supporting Wikipedia documents in three hops",
            "ifbench": "answer a query while following verifiable formatting/content constraints (draft, then fix)"}[a.ds]
    gm = Glitchmap(llm, task=a.ds, task_description=desc, config=Config(max_workers=12, cert_rounds=2, max_modes=10))
    gm.fit(tr[:half], cert_traces=tr[half:])
    gm.taxonomy.save(XM / "tax" / a.ds / "glitchmap-taxonomy.json")
    rep = gm.reports[-1]
    log(f"glitchmap {a.ds}: certified={rep.certified} provisional={len(rep.provisional)} coverage={rep.coverage:.2f}")


def cmd_tax_adamast(a):
    out = XM / "tax" / a.ds / "adamast"
    env = dict(os.environ, OPENAI_BASE_URL=f"{PROXY}/t/{a.ds}-adamast-gen/v1", OPENAI_API_KEY="proxy",
               PYTHONUTF8="1")
    py = INFRA / "adamast-venv/bin/python"
    cmd = [str(py), str(Path(__file__).with_name("adamast_gen.py")), str(XM / "tax" / a.ds / "adamast-traces.jsonl"),
           str(out), STRONG]
    log("running", " ".join(cmd))
    r = subprocess.run(cmd, env=env)
    log(f"adamast {a.ds}: exit {r.returncode}")


def cmd_base(a):
    fsw, dspy, bench, roles = setup(a.ds)
    dspy.configure(lm=make_lm(dspy, f"{a.ds}-base-task"))
    rows = splits(roles, a.n_dev)["dev"]
    t0 = time.time()
    dev = evaluate(dspy, bench, bench.make_program()(), rows, a.threads)
    out = XM / "runs" / a.ds / "base"
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps({"ds": a.ds, "arm": "base", "dev": dev,
                                                 "dev_mean": sum(dev.values()) / len(dev),
                                                 "wall_s": round(time.time() - t0)}, indent=1))
    log(f"base {a.ds}: DEV {sum(dev.values()) / len(dev):.4f} n={len(dev)}")


def cmd_reeval(a):
    fsw, dspy, bench, roles = setup(a.ds)
    dspy.configure(lm=make_lm(dspy, f"{a.ds}-gepa-reeval-task"))
    anchor = LOCAL_RUNS / ANCHORS[a.ds] / "worker"
    best = json.loads((anchor / "gepa-best-program.json").read_text())
    prog = bench.make_program()()
    named = dict(prog.named_predictors())
    assert set(named) == set(best["instructions"]), (sorted(named), sorted(best["instructions"]))
    for n, text in best["instructions"].items():
        named[n].signature = named[n].signature.with_instructions(text)
    rows = splits(roles, a.n_dev)["dev"]
    orig = {}
    for line in (anchor / "eval-gepa-DEV.jsonl").read_text().splitlines():
        r = json.loads(line)
        orig[r["uid"]] = r["score"]
    t0 = time.time()
    dev = evaluate(dspy, bench, prog, rows, a.threads)
    out = XM / "runs" / a.ds / "gepa-s0"
    out.mkdir(parents=True, exist_ok=False)
    matched = [k for k in dev if k in orig]
    res = {"ds": a.ds, "arm": "gepa", "seed": 0, "source": str(anchor), "metric_calls": best.get("total_metric_calls") or best.get("total_num_evals"),
           "candidates": best.get("num_candidates"), "instructions": best["instructions"], "dev": dev,
           "dev_mean": sum(dev.values()) / len(dev),
           "dev_original_gmicloud": {k: orig[k] for k in matched},
           "dev_mean_original_gmicloud": sum(orig[k] for k in matched) / max(1, len(matched)),
           "dev_items_matched_original": len(matched), "wall_s": round(time.time() - t0), "code": code_version()}
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    log(f"reeval {a.ds}: open-inference DEV {res['dev_mean']:.4f} vs original GMICloud "
        f"{res['dev_mean_original_gmicloud']:.4f} ({len(matched)} items matched)")


class EnricherProgress:
    """Logs every 20th enricher call: how often diagnosis actually reached reflection."""

    def __init__(self, name, fn, stats):
        self.name, self.fn, self.stats, self.n = name, fn, stats, 0

    def __call__(self, **kw):
        out = self.fn(**kw)
        self.n += 1
        if self.n % 20 == 1:
            log(f"[{self.name}] enricher call {self.n}: {self.stats()}")
        return out


class ProposalLog:
    """gepa callback: keeps the reflection prompts so we can check what each arm's reflection actually saw."""

    def __init__(self, path: Path):
        self.path, self.lock, self.n = path, threading.Lock(), 0

    def on_proposal_end(self, event):
        with self.lock:
            self.n += 1
            with self.path.open("a") as f:
                f.write(json.dumps({"iteration": event.get("iteration"), "prompts": event.get("prompts"),
                                    "new": event.get("new_instructions")}, default=str) + "\n")


def cmd_run(a):
    fsw, dspy, bench, roles = setup(a.ds)
    from glitchmap.integrations.gepa import segment_dspy_batch
    sp = splits(roles, a.n_dev)
    anchor = json.loads((RIDER / "configs/operational" / CONTRACTS[a.ds]).read_text())["gepa"]
    budget = a.budget or anchor["max_metric_calls"]
    tag = f"{a.ds}-{a.arm}-s{a.seed}"
    out = XM / "runs" / a.ds / f"{a.arm}-s{a.seed}"
    if out.exists():  # GEPA would silently resume from a saved state in log_dir: never reuse a run directory
        raise SystemExit(f"{out} exists; move it away first")
    out.mkdir(parents=True)
    task_lm, refl_lm = make_lm(dspy, tag + "-task"), make_lm(dspy, tag + "-reflect", model=STRONG)
    dspy.configure(lm=task_lm)
    names, fb = names_map(bench), feedback_fn(bench)
    plog = ProposalLog(out / "proposals.jsonl")
    gepa_kwargs: dict = {"callbacks": [plog]}
    extra: dict = {}
    if a.arm == "adamast":
        from failure_taxonomy import LLMFailureJudge, TaxonomyFeedbackEnricher, load_taxonomy
        judge_lm = make_lm(dspy, tag + "-judge", model=STRONG)
        tax = load_taxonomy(XM / "tax" / a.ds / "adamast" / "taxonomy.json")
        def judge_text(prompt: str) -> str:
            # dspy returns {"text", "reasoning_content"} instead of a str when the model reasons
            out = judge_lm(prompt)[0]
            return out["text"] if isinstance(out, dict) else out

        judge = LLMFailureJudge(taxonomy=tax, lm=judge_text, max_workers=3)
        inner = TaxonomyFeedbackEnricher(judge=judge, log=lambda m: log(m))

        def enricher(**kw):
            kw["eval_batch"] = segment_dspy_batch(kw["eval_batch"], names)  # segmentation only; score-blind as theirs
            return inner(**kw)
        gepa_kwargs["reflective_dataset_enricher"] = EnricherProgress("adamast", enricher, inner.summary)
        extra["summary"] = inner.summary
        extra["taxonomy_codes"] = len(tax)
    elif a.arm in ("glitchmap", "glitchmap-online"):
        from glitchmap import Config, Glitchmap, OpenRouterLLM, Taxonomy
        from glitchmap.integrations.gepa import GlitchmapEnricher
        os.environ["OPENROUTER_API_KEY"] = "proxy"
        llm = OpenRouterLLM(STRONG, provider=None, base_url=f"{PROXY}/t/{tag}-judge/v1", temperature=0.0,
                            max_tokens=16384)
        online = a.arm == "glitchmap-online"
        # frozen: the taxonomy as fitted, judge only when something is certified (as AdaMAST's frozen taxonomy).
        # online: uncovered findings become candidates, silent modes retire, candidates are certified on the last 60
        # minibatch runs every 45 new runs; the judge reads every failed run so that new modes can be found.
        gm = Glitchmap(llm, task=a.ds, taxonomy=Taxonomy.load(XM / "tax" / a.ds / "glitchmap-taxonomy.json"),
                       config=Config(max_workers=3, judge_only_certified=not online))
        enr = GlitchmapEnricher(gm, observe=online, log=lambda m: log(m),
                                preprocess=lambda b: segment_dspy_batch(b, names, feedback=fb),
                                certify_every=45 if online else 0, certify_window=60)
        gepa_kwargs["reflective_dataset_enricher"] = EnricherProgress(
            "glitchmap", enr, lambda: {"plans": len(enr.plans), "targeted": sum(p["mode"] is not None for p in enr.plans),
                                       "judged": sum(p["judged"] for p in enr.plans)})
        gepa_kwargs["callbacks"].append(enr.callback())
        extra["plans"] = lambda: enr.plans
        extra["taxonomy_certified"] = len([m for m in gm.taxonomy.judged() if m.status == "certified"])
        if online:
            extra["online"] = lambda: {"recerts": enr.recerts, "lineage": [e.model_dump() if hasattr(e, "model_dump")
                                       else vars(e) for e in gm.taxonomy.lineage],
                                       "final": {m.id: str(m.status) for m in gm.taxonomy.modes}}
    assert (anchor["reflection_minibatch_size"], anchor["candidate_selection_strategy"], anchor["use_merge"],
            anchor["skip_perfect_score"]) == (3, "pareto", False, True), anchor
    opt = dspy.GEPA(metric=bench.feedback_metric(), max_metric_calls=budget, reflection_lm=refl_lm,
                    reflection_minibatch_size=3, candidate_selection_strategy="pareto", use_merge=False,
                    skip_perfect_score=True, num_threads=a.threads, failure_score=0.0, perfect_score=1.0,
                    log_dir=str(out / "gepa"), track_stats=True, seed=a.seed, gepa_kwargs=gepa_kwargs)
    t0 = time.time()
    tuned = opt.compile(bench.make_program()(), trainset=[bench.example(r) for r in sp["train"]],
                        valset=[bench.example(r) for r in sp["val"]])
    opt_s = time.time() - t0
    dr = getattr(tuned, "detailed_results", None)
    instr = {n: p.signature.instructions for n, p in tuned.named_predictors()}
    t1 = time.time()
    dev = evaluate(dspy, bench, tuned, sp["dev"], a.threads * 2)
    res = {"ds": a.ds, "arm": a.arm, "seed": a.seed, "budget": budget, "code": code_version(),
           "models": {"task": MODEL, "diagnostic": STRONG}, "root": str(XM),
           "metric_calls": getattr(dr, "total_metric_calls", None),
           "candidates": len(getattr(dr, "candidates", []) or []) if dr is not None else None,
           "val_best": max(getattr(dr, "val_aggregate_scores", [0]) or [0]) if dr is not None else None,
           "instructions": instr, "dev": dev, "dev_mean": sum(dev.values()) / len(dev),
           "proposals": plog.n, "opt_wall_s": round(opt_s), "dev_wall_s": round(time.time() - t1)}
    for k, v in extra.items():
        res[k] = v() if callable(v) else v
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    log(f"{tag}: DEV {res['dev_mean']:.4f} val_best {res['val_best']} calls {res['metric_calls']} "
        f"cands {res['candidates']} proposals {plog.n} opt {opt_s / 60:.1f} min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["harvest", "tax-glitchmap", "tax-adamast", "base", "reeval", "run"])
    ap.add_argument("--ds", required=True, choices=list(CONTRACTS))
    ap.add_argument("--arm", choices=["gepa", "adamast", "glitchmap", "glitchmap-online"],
                    help="gepa = plain GEPA, no enricher; glitchmap-online = the taxonomy learns during the run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=0, help="0 = the RIDER anchor's max_metric_calls")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n-dev", type=int, default=300)
    a = ap.parse_args()
    if (XM / "STOP").exists():
        raise SystemExit("STOP file present: " + (XM / "STOP").read_text())
    {"harvest": cmd_harvest, "tax-glitchmap": cmd_tax_glitchmap, "tax-adamast": cmd_tax_adamast,
     "base": cmd_base, "reeval": cmd_reeval, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
