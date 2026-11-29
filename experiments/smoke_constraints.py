"""Smoke test on a tiny constrained-writing task with a deterministic checker (no external data).

Two program forms (pipeline: one call; assembled: draft then repair) run with GLM 5.3 Flash. Then:
  1. induce a taxonomy from contrast pairs on the INDUCE items,
  2. certify it blind on held-out CERT items (3 annotators, one model, three reading styles),
  3. diagnose the pipeline's CERT failures (contrast + triage) and plan one targeted mutation,
  4. write two children of the pipeline instruction: plain reflection vs reflection + glitchmap plan,
  5. evaluate parent and both children on DEV items (never used above) and run the causal check.
This is a smoke test of the machinery (n is tiny), not evidence that the method helps.

Usage: uv run python experiments/smoke_constraints.py [--env PATH] [--items 60] [--workers 16]
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel

from glitchmap import Config, CostMeter, Glitchmap, OpenRouterLLM, Planner, Step, Trace, load_env_file
from glitchmap.causal import causal_check
from glitchmap.judge import Triage

TOPICS = ["the sea", "a lighthouse", "winter mornings", "a broken clock", "city rain", "an old library",
          "a mountain trail", "coffee", "a train station", "a lost key", "desert stars", "a market at dawn"]
WORDS = ["silver", "quiet", "ember", "harbor", "violet", "copper", "lantern", "thunder"]


def make_items(n: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    items = []
    for i in range(n):
        cons = []
        cons.append(("words", rng.randint(18, 32)))
        pool = [("lower", None), ("include", rng.choice(WORDS)), ("no_comma", None), ("end", "!"),
                ("start", rng.choice(["Every", "Under", "Beyond", "Only"])), ("twice", rng.choice(WORDS)),
                ("no_the", None), ("short_words", 7)]
        cons += rng.sample(pool, 3)
        items.append({"id": f"i{i:03d}", "topic": rng.choice(TOPICS), "constraints": cons})
    return items


def describe(c) -> str:
    kind, v = c
    return {"words": f"exactly {v} words", "lower": "only lowercase letters (no capital letters at all)",
            "include": f"must contain the word '{v}'", "no_comma": "no commas", "end": "must end with '!'",
            "start": f"must start with the word '{v}'", "twice": f"use the word '{v}' exactly twice",
            "no_the": "never use the word 'the'", "short_words": f"no word longer than {v} letters"}[kind]


def check(text: str, c) -> bool:
    kind, v = c
    t = text.strip()
    if kind == "words":
        return len(t.split()) == v
    if kind == "lower":
        return t == t.lower()
    if kind == "include":
        return re.search(rf"\b{re.escape(v)}\b", t, re.I) is not None
    if kind == "no_comma":
        return "," not in t
    if kind == "end":
        return t.endswith(v)
    if kind == "start":
        return t.split()[0].strip(".,!?").lower() == v.lower() if t.split() else False
    if kind == "twice":
        return len(re.findall(rf"\b{re.escape(v)}\b", t, re.I)) == 2
    if kind == "no_the":
        return re.search(r"\bthe\b", t, re.I) is None
    if kind == "short_words":
        return all(len(re.sub(r"[^A-Za-z]", "", w)) <= v for w in t.split())
    raise ValueError(kind)


def score(text: str, item) -> float:
    return sum(check(text, c) for c in item["constraints"]) / len(item["constraints"])


def task_text(item) -> str:
    return f"Topic: {item['topic']}\nConstraints: " + "; ".join(describe(c) for c in item["constraints"])


class Out(BaseModel):
    text: str


class NewInstruction(BaseModel):
    instruction: str


BASE = "Write one sentence about the topic that satisfies every constraint."
REPAIR = "You get a task and a draft. Check the draft against every constraint and return a corrected sentence."


def run_form(llm, item, form: str, instruction: str, cand: str, sample: int = 0) -> Trace:
    task = task_text(item)
    steps = []
    try:
        d = llm.json(instruction, task, Out, tag=f"program:{form}").text
        steps.append(Step(component="write", inputs=task, output=d))
        out = d
        if form == "assembled":
            r = llm.json(REPAIR, f"{task}\nDraft: {d}", Out, tag=f"program:{form}").text
            steps.append(Step(component="repair", inputs=f"draft: {d}", output=r))
            out = r
    except Exception as e:
        steps.append(Step(component="write", inputs=task, output="", error=str(e)[:200]))
        out = ""
    return Trace(trace_id=f"{item['id']}:{form}:{cand}:{sample}", input_key=item["id"], task="constraints",
                 form=form, candidate=cand, inputs=task, output=out, score=score(out, item), steps=steps,
                 gold="(constraint checker)")


def reflect(llm, instruction: str, failures: list[Trace], extra: str) -> str:
    lines = [f"- task: {t.inputs}\n  output: {t.output}\n  score: {t.score:.2f}" for t in failures[:10]]
    user = (f"CURRENT INSTRUCTION:\n{instruction}\n\nRUNS THAT FAILED (score = share of constraints met):\n"
            + "\n".join(lines) + (f"\n\nDIAGNOSIS:\n{extra}" if extra else "")
            + "\n\nWrite an improved instruction for the same model. Keep it general (no item-specific content).")
    sys = "You improve the instruction of one step of an LLM program from its failures."
    return llm.json(sys, user, NewInstruction, tag="reflect", temperature=0.0).instruction


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=r"C:\projects\rider-4d\.env")
    ap.add_argument("--items", type=int, default=60)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--max-usd", type=float, default=2.0)
    a = ap.parse_args()
    load_env_file(a.env)
    assert a.workers <= 48
    t0 = time.time()
    meter = CostMeter()
    prog = OpenRouterLLM(temperature=0.7, meter=meter, name="glm-program")
    gm_llm = OpenRouterLLM(temperature=0.0, meter=meter, name="glm-glitchmap")
    items = make_items(a.items)
    third = len(items) // 3
    induce_i, cert_i, dev_i = items[:third], items[third : 2 * third], items[2 * third :]
    out_dir = Path("runs") / time.strftime("smoke-%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    def run_many(jobs):
        with ThreadPoolExecutor(a.workers) as ex:
            return list(ex.map(lambda j: run_form(prog, *j), jobs))

    # 1-2: forms on INDUCE and CERT
    ind = run_many([(it, f, BASE, "base") for it in induce_i for f in ("pipeline", "assembled")])
    cer = run_many([(it, f, BASE, "base") for it in cert_i for f in ("pipeline", "assembled")])
    print(f"forms done: ${meter.usd:.4f}")
    gm = Glitchmap(gm_llm, task="constraints", task_description="write one sentence meeting stated constraints",
                   config=Config(max_workers=a.workers, cert_rounds=2, max_modes=8))
    gm.fit(ind, cert_traces=cer)
    rep = gm.reports[-1]
    print(f"taxonomy v{gm.taxonomy.version}: certified={rep.certified} provisional={rep.provisional} "
          f"retired={rep.retired} coverage={rep.coverage:.2f} ${meter.usd:.4f}")
    assert meter.usd < a.max_usd

    # 3: diagnose the pipeline's CERT runs, plan
    pipe_cert = [t for t in cer if t.form == "pipeline"]
    tri = Triage(policy="failures")
    diags = gm.diagnose(cer, triage=tri)
    skipped = sum(1 for d in diags if d.skipped)
    gm.planner = Planner(allow_none=False, policy="thompson_off")
    plan = gm.plan(cer, diags, components=["write"])
    print(f"plan: {plan.mode_id} ({plan.rationale})")

    # 4: two children
    fails = [t for t in pipe_cert if t.failed()]
    child_plain = reflect(gm_llm, BASE, fails, "")
    child_gm = reflect(gm_llm, BASE, fails, plan.feedback)

    # 5: DEV evaluation, parent and children, `samples` runs each
    arms = {"parent": BASE, "plain": child_plain, "glitchmap": child_gm}
    jobs = [(it, "pipeline", ins, arm, s) for arm, ins in arms.items() for it in dev_i for s in range(a.samples)]
    dev = run_many(jobs)
    per = {arm: {} for arm in arms}
    for t in dev:
        per[t.candidate].setdefault(t.input_key, []).append(t.score)
    mean_item = {arm: {k: sum(v) / len(v) for k, v in d.items()} for arm, d in per.items()}
    parent_dev = [t for t in dev if t.candidate == "parent"]
    pdiag = gm.diagnose(parent_dev, triage=tri, contrast=False)
    fired = {next(t.input_key for t in parent_dev if t.trace_id == d.trace_id) for d in pdiag
             if plan.mode_id in d.mode_ids()}
    v_gm = causal_check(plan.mode_id, mean_item["parent"], mean_item["glitchmap"], fired)
    v_plain = causal_check(plan.mode_id, mean_item["parent"], mean_item["plain"], fired)
    pass_rate = {arm: sum(1 for t in dev if t.candidate == arm and t.score == 1.0)
                 / sum(1 for t in dev if t.candidate == arm) for arm in arms}
    summary = {
        "n_items": {"induce": len(induce_i), "cert": len(cert_i), "dev": len(dev_i)}, "samples": a.samples,
        "form_pass_rate_cert": {f: sum(1 for t in cer if t.form == f and t.score == 1.0) / len(cert_i)
                                for f in ("pipeline", "assembled")},
        "taxonomy_version": gm.taxonomy.version,
        "certification": {k: v for k, v in rep.as_dict().items() if k != "per_mode"},
        "per_mode": rep.per_mode,
        "diagnose_cert": {"runs": len(diags), "skipped_by_triage": skipped,
                          "judged": len(diags) - skipped},
        "plan": plan.model_dump(),
        "children": {"plain": child_plain, "glitchmap": child_gm},
        "dev_mean_score": {arm: sum(v.values()) / len(v) for arm, v in mean_item.items()},
        "dev_pass_rate": pass_rate,
        "causal_glitchmap_vs_parent": v_gm.model_dump(),
        "causal_plain_vs_parent": v_plain.model_dump(),
        "cost": meter.summary(),
        "wall_s": round(time.time() - t0, 1),
    }
    gm.taxonomy.save(out_dir / "taxonomy.json")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "traces.jsonl").write_text("\n".join(t.model_dump_json() for t in ind + cer + dev), encoding="utf-8")
    print("=== GLITCHMAP SMOKE RESULT ===")
    print(json.dumps({k: summary[k] for k in ("n_items", "form_pass_rate_cert", "certification", "dev_mean_score",
                                                "dev_pass_rate", "cost", "wall_s")}, indent=1, default=str))
    print("plan:", plan.mode_id, "|", plan.rationale)
    print("causal glitchmap:", v_gm.verdict, f"targeted {v_gm.targeted_delta:+.3f} {v_gm.targeted_ci}",
          f"other {v_gm.other_delta:+.3f}")
    print("causal plain    :", v_plain.verdict, f"targeted {v_plain.targeted_delta:+.3f}",
          f"other {v_plain.other_delta:+.3f}")
    print("saved:", out_dir)


if __name__ == "__main__":
    main()
