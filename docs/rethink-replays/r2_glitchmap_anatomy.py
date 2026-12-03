"""R2. Why GLITCHMAP 1.x acted so rarely, why so little was certified, and what the metric already knows.

1. Coverage: plans / judged runs / targeted mutations / verdicts of every whole run with GLITCHMAP.
2. What the judge was shown: the trace adapter's `output` field (length cap, non-scored fields) and the modes and
   signals that turn out to describe the rendering, not the program.
3. Power of the certification gates (per-mode kappa lower bound >= 0.40, lift lower bound > 0, support >= 2), with
   glitchmap's own statistics code, for the offline set (57 failed / 63 passed) and the online window (60 runs).
4. Deterministic failure signatures read from the metric's own feedback and the trace (no model call): coverage of
   the base program's failures, and how fixable each signature is in the saved GEPA runs (same validation items).
No model call.
"""

from __future__ import annotations

import importlib.util
import json
import random
import re
import string
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, OUT, load, mean, val_vec

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("gm_stats", REPO / "src" / "glitchmap" / "stats.py")
gm_stats = importlib.util.module_from_spec(spec)
sys.modules["gm_stats"] = gm_stats
spec.loader.exec_module(gm_stats)
res = {}

# ------------------------------------------------------------------------------------------------ 1. coverage
print("1. GLITCHMAP inside whole GEPA runs")
print("stand ds      arm               proposals  judged runs/proposal (0/1/2/3+)   targeted  modes used            verdicts on targeted       verdicts on plain")
tot_t = tot_inc = 0
for stand in ("glm", "luna"):
    for ds in ("hotpot", "ifbench", "hover"):
        for arm in ("glitchmap-s0", "glitchmap-online-s0"):
            p = DATA / stand / "runs" / ds / arm / "result.json"
            if not p.exists():
                continue
            r = load(p)
            pl = r["plans"]
            jd = Counter(min(3, x.get("judged") or 0) for x in pl)
            tg = [x for x in pl if x.get("mode")]
            vt = Counter(x.get("verdict") for x in tg)
            vp = Counter(x.get("verdict") for x in pl if not x.get("mode"))
            tot_t += len(tg)
            tot_inc += vt.get("inconclusive", 0)
            print(f"{stand:<5} {ds:<7} {arm.replace('-s0', ''):<17} {len(pl):>5}      {jd[0]:>3}/{jd[1]:>3}/{jd[2]:>3}/{jd[3]:>3}                 {len(tg):>3}     {dict(Counter(x['mode'] for x in tg))!s:<22}{dict(vt)!s:<26} {dict(vp)}")
            res[f"1/{stand}/{ds}/{arm}"] = dict(proposals=len(pl), judged=dict(jd), targeted=len(tg), verdicts_targeted=dict(vt))
print(f"  targeted mutations in all runs: {tot_t}; causal verdict 'inconclusive': {tot_inc} (the check needs >= 3 targeted items; a minibatch has 3 items and usually 1 failure)")

# --------------------------------------------------------------------------------------- 2. what the judge saw
print("\n2. What the judge was shown (base-program traces used for induction and certification)")
TAX = REPO / "results" / "xm-20261130" / "tax"
traces = {}
for ds in ("hotpot", "hover", "ifbench"):
    tr = [json.loads(line) for line in (TAX / ds / "glitchmap-traces.jsonl").read_text(encoding="utf-8").splitlines()]
    for t in tr:
        t["score"] = float(t["score"]) if t["score"] not in (None, "None") else None
    traces[ds] = tr
    cap = mean(1.0 if len(t["output"]) >= 3000 else 0.0 for t in tr)
    first = Counter(t["output"].split(":")[0] for t in tr).most_common(1)[0][0]
    extra = mean(1.0 if re.search(r"\n(hop\d_docs|retrieved_docs|reasoning):", t["output"]) else 0.0 for t in tr)
    step_cap = mean(1.0 if any(len(s["inputs"]) >= 3000 for s in t["steps"]) else 0.0 for t in tr)
    print(f"  {ds:<8} runs {len(tr)}: `output` cut at the 3000-character cap in {100 * cap:.0f} %; starts with field `{first}`; contains non-scored fields (retrieved documents) in {100 * extra:.0f} %; a step input cut at 3000 in {100 * step_cap:.0f} %")
    res[f"2/{ds}"] = dict(output_capped=cap, has_unscored_fields=extra, step_capped=step_cap)
for stand, root in (("GLM", REPO / "results" / "xm-20261130" / "tax"), ("Luna", REPO / "results" / "xm-luna-20261202" / "tax")):
    for ds in ("hotpot", "hover", "ifbench"):
        cert = load(root / ds / "glitchmap-taxonomy.json")["certification"]
        nf, np_ = cert["n_failed"], cert["n_passed"]
        for mid, pm in cert["per_mode"].items():
            ff, fp = pm.get("fired_failed", 0), pm.get("fired_passed", 0)
            if (ff + fp) / (nf + np_) >= 0.7:
                print(f"  {stand} {ds}: {mid} '{pm['name'][:55]}' fires on {ff}/{nf} failed and {fp}/{np_} passed runs (kappa {pm.get('kappa')}) - it describes the rendered trace, not a failure")

# --------------------------------------------------------------------------------- 3. power of certification
print("\n3. Probability that a REAL mode is certified (3 annotators, each sees a true instance with sensitivity 0.85 / 0.75 and fires falsely on 2 % of other runs)")


def p_certify(n_failed, n_passed, prev, sens, fpr=0.02, sims=100, kappa_floor=0.40, seed=0):
    rng = random.Random(seed)
    ok = 0
    for s in range(sims):
        rows, truth = [], []
        for i in range(n_failed + n_passed):
            failed = i < n_failed
            has = failed and rng.random() < prev
            rows.append([1 if rng.random() < (sens if has else fpr) else 0 for _ in range(3)])
            truth.append(failed)
        maj = [sum(r) * 2 > 3 for r in rows]
        ff = sum(1 for m, f in zip(maj, truth) if m and f)
        fp = sum(1 for m, f in zip(maj, truth) if m and not f)
        kappa = gm_stats.fleiss_kappa_binary(rows)
        kci = gm_stats.bootstrap_kappa_ci(rows, n_boot=120, seed=s) if kappa is not None else None
        reliable = (kci is not None and kci[0] >= kappa_floor) or (kci is None and kappa is not None and kappa >= 0.60)
        lift_lo = gm_stats.newcombe_diff_ci(ff, n_failed, fp, n_passed)[0]
        ok += reliable and lift_lo > 0 and ff >= 2
    return ok / sims


for label, nf, np_ in (("offline set, 57 failed / 63 passed", 57, 63), ("online window of 60 runs, 20 failed / 40 passed", 20, 40), ("online window of 45 runs, 12 failed / 33 passed", 12, 33)):
    for sens in (0.85, 0.75):
        line = f"  {label:<48} sensitivity {sens}: "
        for prev in (0.05, 0.10, 0.20, 0.35):
            pc = p_certify(nf, np_, prev, sens, seed=int(100 * prev))
            line += f"prevalence {int(100 * prev)} % -> {100 * pc:.0f} %;  "
            res[f"3/{nf}-{np_}/{sens}/{prev}"] = pc
        print(line)

# ----------------------------------------------------------------------------- 4. deterministic signatures


def norm(s):
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def field(text, name, nxt=None):
    m = re.search(rf"(?:^|\n){name}:\s*(.*?)(?=\n\w+:|\Z)", text, re.S)
    return m.group(1).strip() if m else ""


def sig_hotpot(t):
    ans = norm(field(t["output"], "answer"))
    gold = norm(t.get("gold") or "")
    fin = next((s for s in t["steps"] if s["component"].startswith("final_answer")), None)
    summ = norm(fin["inputs"]) if fin else ""
    if not gold:
        return "other"
    if gold in ("yes", "no"):
        return "yes/no question answered with a sentence" if ans.startswith(gold) else "yes/no polarity wrong"
    if gold in ans:
        return "verbose: gold span inside a longer answer"
    if ans and ans in gold:
        return "partial: answer is a fragment of the gold span"
    if gold in summ:
        return "wrong span although gold is in the summaries"
    seen = norm(" ".join(s["inputs"] for s in t["steps"]))
    return "gold absent from summaries but in retrieved text" if gold in seen else "gold never retrieved (in captured text)"


def sig_hover(t):
    fb = (t.get("meta") or {}).get("feedback", "")
    m = re.search(r"missed the following relevant evidence documents: \{(.*?)\}", fb, re.S)
    missed = [x for x in (m.group(1).split("', '") if m and m.group(1).strip() else []) if x.strip()]
    qs = [field(s["output"], "query") for s in t["steps"] if s["component"].startswith("create_query")]
    degenerate = any(len(q) < 12 or norm(q) in ("none", "supported", "not supported", "refuted") for q in qs)
    if degenerate:
        return f"a hop query is not a query ('{'/'.join(q[:12] for q in qs if len(q) < 12)[:24]}...')" if False else "a hop query is not a query (e.g. 'None', 'Supported')"
    return "missed 1 gold document" if len(missed) == 1 else "missed 2+ gold documents" if len(missed) >= 2 else "other"


IF_TYPES = [("repeat the request", "repeat request verbatim"), ("placeholder", "placeholders"), ("sentence", "sentence count"), ("paragraph", "paragraphs"),
            ("word", "word count / keywords"), ("keyword", "word count / keywords"), ("letter", "letter / case"), ("capital", "letter / case"), ("lowercase", "letter / case"),
            ("language", "language"), ("json", "format"), ("markdown", "format"), ("bullet", "format"), ("title", "format"), ("section", "format"), ("end", "start / end phrase"), ("start", "start / end phrase")]


def sig_ifbench(t):
    fb = (t.get("meta") or {}).get("feedback", "")
    part = fb.split("did not follow the following instructions properly:")
    if len(part) < 2:
        return "other"
    unmet = [x.strip() for x in part[1].strip().split("\n") if x.strip()]
    kinds = []
    for u in unmet:
        ul = u.lower()
        kinds.append(next((name for key, name in IF_TYPES if key in ul), "other constraint"))
    refusal = bool(re.search(r"\b(i can(?:no|')t|i am unable|i'm unable|i won't)\b", field(t["output"], "response")[:300].lower()))
    k = kinds[0] if kinds else "other"
    return f"{k} (model refused)" if refusal and k == "repeat request verbatim" else k


SIG = {"hotpot": sig_hotpot, "hover": sig_hover, "ifbench": sig_ifbench}
print("\n4. Deterministic signatures of the base program's failures (from the metric's feedback and the trace), and their fate in the saved GEPA runs")
for ds in ("hotpot", "hover", "ifbench"):
    tr = traces[ds]
    states = []
    for stand in ("glm", "luna"):
        for d in sorted((DATA / stand / "runs" / ds).glob("*")):
            p = d / "gepa" / "state.json"
            if p.exists():
                states.append(load(p))
    by = defaultdict(list)
    for i, t in enumerate(tr):
        if t["score"] is not None and t["score"] < 1.0:
            by[SIG[ds](t)].append(100 + i)  # taxonomy traces are PARETO[100:300] in order = GEPA validation ids 100..299
    nfail = sum(len(v) for v in by.values())
    print(f"  {ds}: {nfail} failed base-program runs of {len(tr)}; fate over {len(states)} GEPA runs on the same items")
    print("     signature                                              share of failures   seed still fails   best program solves   some candidate solves   nobody solves")
    for name, ids in sorted(by.items(), key=lambda kv: -len(kv[1])):
        seed_f, best_s, any_s = [], [], []
        for st in states:
            n = len(st["prog_candidate_val_subscores"])
            vecs = [val_vec(st, j) for j in range(n)]
            best = max(range(n), key=lambda j: mean(vecs[j].values()))
            for v in ids:
                if vecs[0][v] < 1.0:
                    seed_f.append(1.0)
                    best_s.append(1.0 if vecs[best][v] >= 1.0 else 0.0)
                    any_s.append(1.0 if max(x[v] for x in vecs) >= 1.0 else 0.0)
                else:
                    seed_f.append(0.0)
        print(f"     {name:<56} {100 * len(ids) / nfail:5.1f} % (n {len(ids):>2})      {100 * mean(seed_f):5.1f} %            {100 * mean(best_s):5.1f} %              {100 * mean(any_s):5.1f} %               {100 * (1 - mean(any_s)):5.1f} %")
        res[f"4/{ds}/{name}"] = dict(n=len(ids), share=len(ids) / nfail, seed_fails=mean(seed_f), best_solves=mean(best_s), any_solves=mean(any_s))
(OUT / "r2.json").write_text(json.dumps(res, indent=1))
