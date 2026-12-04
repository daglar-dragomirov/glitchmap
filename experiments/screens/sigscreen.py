"""G5 screen: can an LLM write executable failure signatures that certify on held-out runs, for any agent system?

Per dataset: the base program's saved runs (``<data_root>/tax/<ds>/glitchmap-traces.jsonl``) are split in two halves
by a hash of the input key. The LLM sees only half A (contrast batches of failed and passed runs, the same prompt for
every dataset: no dataset-specific hint beyond the task name) and writes predicates over the universal record view;
they are certified and a non-redundant set is selected on half B only. The hand-written signatures of the rethink
report (section 1.5), re-expressed in the same predicate language, are the reference: their recovery is measured by
Jaccard overlap on half B's failures.

Fixed rule (docs/SCREENS.md, G5, written before the run): ACCEPT iff on every dataset the selected set covers >= 70 %
of half-B failures with >= 2 signatures, at least 5 of the 7 major hand signatures (share >= 10 %) are recovered
(Jaccard >= 0.5 with one selected signature), and the run costs <= $1. Otherwise REJECT with the failing clause.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from glitchmap.llm import OpenRouterLLM
from glitchmap.signatures import (
    CertRule,
    Signature,
    certify,
    induce_predicates,
    jaccard,
    prefer_refinements,
    record_view,
    refine_predicates,
    score_of,
    select_cover,
    split_half,
    union_coverage,
)

A = "field_of(r['output'], 'answer')"
IFB = "r['feedback'].split('did not follow the following instructions properly:')"
FIRST = f"({IFB}[-1].strip().splitlines() or [''])[0].lower()"
MISSED = "items(r['feedback'].split('missed the following relevant evidence documents:')[-1])"
DEGEN = (
    "any(len(field_of(o, 'query')) < 12 or norm(field_of(o, 'query')) in ('none', 'supported', 'not supported', "
    "'refuted') for o in step_outputs(r, 'create_query'))"
)
REFUSED = "rx(r\"\\b(i can(?:no|')t|i am unable|i'm unable|i won't)\\b\", field_of(r['output'], 'response')[:300])"

HAND = {  # rethink report 1.5, the same facts in the predicate language; "major" = share >= 10 % of failures there
    "hotpot": [
        (
            "yes/no answered with a sentence",
            f"norm(r['gold']) in ('yes', 'no') and norm({A}).startswith(norm(r['gold']))"
            f" and norm({A}) != norm(r['gold'])",
            False,
        ),
        (
            "verbose: gold span inside a longer answer",
            f"norm(r['gold']) not in ('', 'yes', 'no') and has({A}, r['gold']) and norm({A}) != norm(r['gold'])",
            True,
        ),
        (
            "partial: answer is a fragment of the gold",
            f"norm(r['gold']) not in ('', 'yes', 'no') and norm({A}) != ''"
            f" and norm({A}) in norm(r['gold']) and norm({A}) != norm(r['gold'])",
            False,
        ),
        (
            "gold retrieved but lost before the final step",
            f"norm(r['gold']) not in ('', 'yes', 'no') and not has({A}, "
            "r['gold']) and has(' '.join(step_inputs(r)), r['gold']) and not has(' '.join(step_inputs(r, "
            "'final_answer')), r['gold'])",
            True,
        ),
        (
            "gold never retrieved",
            f"norm(r['gold']) not in ('', 'yes', 'no') and not has({A}, r['gold']) and not "
            "has(' '.join(step_inputs(r)), r['gold'])",
            True,
        ),
    ],
    "hover": [
        (
            "missed 1 gold document",
            f"'missed the following' in r['feedback'] and len({MISSED}) == 1 and not {DEGEN}",
            True,
        ),
        (
            "missed 2+ gold documents",
            f"'missed the following' in r['feedback'] and len({MISSED}) >= 2 and not {DEGEN}",
            True,
        ),
        ("a hop query is not a query", DEGEN, False),
    ],
    "ifbench": [
        ("repeat the request verbatim", f"len({IFB}) > 1 and 'repeat the request' in {FIRST} and not {REFUSED}", True),
        (
            "repeat the request, model refused",
            f"len({IFB}) > 1 and 'repeat the request' in {FIRST} and {REFUSED}",
            True,
        ),
        (
            "sentence count",
            f"len({IFB}) > 1 and 'sentence' in {FIRST} and 'repeat the request' not in {FIRST} and "
            f"'placeholder' not in {FIRST}",
            False,
        ),
    ],
}


def load(path: Path) -> tuple[list[dict], list[float], list[str]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [t for t in rows if score_of(t) is not None]
    return [record_view(t) for t in rows], [score_of(t) for t in rows], [str(t.get("input_key")) for t in rows]


def run_dataset(cfg: dict, tag: str, ds: str, out: Path) -> dict:
    recs, scores, keys = load(Path(cfg["data_root"]) / "tax" / ds / "glitchmap-traces.jsonl")
    fail = [s < 1.0 for s in scores]
    half = split_half(keys, seed=cfg.get("split_seed", cfg.get("seed", 0)), strata=fail)
    fa = [r for r, f, h in zip(recs, fail, half, strict=True) if f and h == 0]
    pa = [r for r, f, h in zip(recs, fail, half, strict=True) if not f and h == 0]
    fb = [r for r, f, h in zip(recs, fail, half, strict=True) if f and h == 1]
    fb_ids = [100 + i for i, (f, h) in enumerate(zip(fail, half, strict=True)) if f and h == 1]
    pb = [r for r, f, h in zip(recs, fail, half, strict=True) if not f and h == 1]
    os.environ["OPENROUTER_API_KEY"] = "proxy"
    llm = OpenRouterLLM(
        cfg["diagnostic_model"],
        provider=None,
        base_url=f"{cfg['proxy']}/t/{tag}-{ds}-induce/v1",
        temperature=0.0,
        max_tokens=16384,
        reasoning_effort=cfg.get("reasoning_effort", "low"),
    )
    t0 = time.time()
    sigs, rejected = induce_predicates(
        llm, fa, pa, task=ds, rounds=cfg["rounds"], per_round_fail=cfg["per_round_fail"],
        per_round_pass=cfg["per_round_pass"], k=cfg["k"], seed=cfg.get("seed", 0), tag=f"{tag}-{ds}",
        repair=cfg.get("repair", False),
    )  # fmt: skip
    rule = CertRule(**cfg.get("cert", {}))
    ref = cfg.get("refine")
    if ref:  # split broad modes, on the induction half only
        kids, rej2 = refine_predicates(
            llm, sigs, fa, pa, task=ds, above=ref["above"], max_false_fire=rule.max_false_fire,
            max_parents=ref["max_parents"], k=ref["k"], seed=cfg.get("seed", 0), tag=f"{tag}-{ds}-refine",
            repair=cfg.get("repair", False),
        )  # fmt: skip
        names = {s.name for s in sigs}
        for kd in kids:  # names must stay unique: they key the selection
            while kd.name in names:
                kd.name += "'"
            names.add(kd.name)
        sigs, rejected = sigs + kids, rejected + rej2
    certs = [certify(s, fb, pb, rule) for s in sigs]
    pool = prefer_refinements(certs, sigs, ref.get("min_share", 0.8)) if ref else certs
    chosen = select_cover(pool, min_gain=cfg.get("min_gain", 0.03))
    cover = union_coverage(certs, chosen)
    hand = [Signature(n, e, source="hand") for n, e, _ in HAND[ds]]
    major = {n for n, _, m in HAND[ds] if m}
    hcerts = [certify(h, fb, pb, rule) for h in hand]
    hall = [certify(h, fb + fa, pb + pa, rule) for h in hand]
    recovery = {}
    for hc in hcerts:
        best = max(
            ((c["name"], jaccard(hc["fires_fail"], c["fires_fail"])) for c in certs if c["name"] in chosen),
            key=lambda x: x[1],
            default=("", 0.0),
        )
        recovery[hc["name"]] = {"major": hc["name"] in major, "best": best[0], "jaccard": round(best[1], 3)}

    def slim(c: dict) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items() if k != "fires_fail"}

    res = {
        "n": len(recs),
        "fail_a": len(fa), "pass_a": len(pa), "fail_b": len(fb), "pass_b": len(pb),
        "proposed": len(sigs) + len([r for r in rejected if r["expr"]]),
        "executable": len(sigs),
        "certified": sum(c["certified"] for c in certs),
        "selected": chosen,
        "coverage_b": round(cover, 4),
        "selected_false_fire_b": round(_union_false_fire(chosen, sigs, pb), 4),
        "hand_coverage_b": round(union_coverage(hcerts, [h["name"] for h in hcerts]), 4),
        "hand_share_all": {h["name"]: round(h["coverage"], 4) for h in hall},
        "recovery": recovery,
        "fixability": fixability(cfg, ds, fb, fb_ids, sigs, chosen, hand) if cfg.get("fates") else None,
        "signatures": [{**s.to_dict(), **slim(c)} for s, c in zip(sigs, certs, strict=True)],
        "rejected": rejected,
        "hand": [slim(c) for c in hcerts],
        "cost_usd": round(llm.meter.usd, 5),
        "llm": llm.meter.summary(),
        "wall_s": round(time.time() - t0),
    }  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


def _assign(records: list[dict], ordered: list[Signature]) -> list[str]:
    """Each record to the first signature (in order) that fires on it, else "other"."""
    fires = [sg.fire(records)[0] for sg in ordered]
    return [next((sg.name for sg, f in zip(ordered, fires, strict=True) if f[i]), "other") for i in range(len(records))]


def _eta2(groups: list[str], ys: list[float]) -> float:
    """Epsilon squared: share of the variance of ys explained by the groups, corrected for their number
    (more modes do not raise it by chance)."""
    if len(ys) < 2:
        return 0.0
    m = sum(ys) / len(ys)
    tot = sum((y - m) ** 2 for y in ys)
    if tot == 0:
        return 0.0
    by: dict[str, list[float]] = {}
    for g, y in zip(groups, ys, strict=True):
        by.setdefault(g, []).append(y)
    ssb = sum(len(v) * (sum(v) / len(v) - m) ** 2 for v in by.values())
    k, n = len(by), len(ys)
    if k < 2 or n <= k:
        return 0.0
    msw = (tot - ssb) / (n - k)
    return (ssb - (k - 1) * msw) / tot  # epsilon squared: eta squared corrected for the number of modes


def fixability(cfg: dict, ds: str, fails: list[dict], ids: list[int], sigs: list[Signature], chosen: list[str],
               hand: list[Signature]) -> dict:  # fmt: skip
    """How well a partition of half-B failures into modes predicts whether GEPA's best program solves the row.

    Unit: (row, saved GEPA run) where the seed program failed the row; outcome: the run's best program solves it.
    Each failure goes to the first mode that fires (selected order for the LM, listed order for the hand set), else
    "other". Statistic: eta squared of the outcome on the mode. Bootstrap over rows for the LM - hand difference."""
    import random

    fates = json.loads(Path(cfg["fates"]).read_text(encoding="utf-8"))["fates"][ds]
    by = {sg.name: sg for sg in sigs}
    lm = _assign(fails, [by[n] for n in chosen])
    hd = _assign(fails, hand)
    rows = []  # (row index, outcome) pairs
    for j, v in enumerate(ids):
        for run in fates:
            sd = run["seed"].get(str(v))
            if sd is not None and sd < 1.0:
                rows.append((j, 1.0 if run["best"].get(str(v), 0.0) >= 1.0 else 0.0))

    def stats(js: list[tuple[int, float]]) -> tuple[float, float]:
        ys = [y for _, y in js]
        return _eta2([lm[j] for j, _ in js], ys), _eta2([hd[j] for j, _ in js], ys)

    e_lm, e_hd = stats(rows)
    rng = random.Random(cfg.get("seed", 0))
    by_row: dict[int, list[tuple[int, float]]] = {}
    for j, y in rows:
        by_row.setdefault(j, []).append((j, y))
    keys = list(by_row)
    diffs = []
    for _ in range(cfg.get("n_boot", 2000)):
        pick = [keys[rng.randrange(len(keys))] for _ in keys]
        a, b = stats([x for k in pick for x in by_row[k]])
        diffs.append(a - b)
    diffs.sort()

    def rates(assign: list[str]) -> dict:
        out: dict[str, list[float]] = {}
        for j, y in rows:
            out.setdefault(assign[j], []).append(y)
        return {k: {"n_pairs": len(v), "best_solves": round(sum(v) / len(v), 3)} for k, v in out.items()}

    return {
        "n_rows": len(keys),
        "n_pairs": len(rows),
        "eta2_lm": round(e_lm, 4),
        "eta2_hand": round(e_hd, 4),
        "diff": round(e_lm - e_hd, 4),
        "diff_ci": (round(diffs[int(0.025 * len(diffs))], 4), round(diffs[int(0.975 * len(diffs)) - 1], 4)),
        "modes_lm": rates(lm),
        "modes_hand": rates(hd),
    }


def _union_false_fire(chosen: list[str], sigs: list[Signature], passes: list[dict]) -> float:
    sel = [s for s in sigs if s.name in set(chosen)]
    if not sel or not passes:
        return 0.0
    fires = [s.fire(passes)[0] for s in sel]
    return sum(any(f[i] for f in fires) for i in range(len(passes))) / len(passes)


def analyze(cfg: dict, results: dict, cost: float) -> dict:
    if cfg.get("rule", {}).get("kind") == "fixability":
        return analyze_fixability(cfg, results, cost)
    per = {}
    for ds, r in results.items():
        if "error" in r:
            per[ds] = {"ok": False, "why": r["error"]}
            continue
        ok = r["coverage_b"] >= cfg["rule"]["min_coverage"] and len(r["selected"]) >= cfg["rule"]["min_selected"]
        per[ds] = {"ok": ok, "coverage_b": r["coverage_b"], "selected": len(r["selected"])}
    majors = [
        (ds, n, v) for ds, r in results.items() if "error" not in r for n, v in r["recovery"].items() if v["major"]
    ]
    recovered = sum(v["jaccard"] >= cfg["rule"]["min_jaccard"] for _, _, v in majors)
    clauses = {
        "coverage": all(v["ok"] for v in per.values()),
        "recovery": recovered >= cfg["rule"]["min_recovered"],
        "cost": cost <= cfg["rule"]["max_cost_usd"],
    }
    return {
        "per_dataset": per,
        "majors_recovered": f"{recovered}/{len(majors)}",
        "clauses": clauses,
        "decision": "ACCEPT" if all(clauses.values())
        else "REJECT (" + ", ".join(k for k, v in clauses.items() if not v) + ")",
    }  # fmt: skip


def analyze_fixability(cfg: dict, results: dict, cost: float) -> dict:
    """G6 rule: the LM partition predicts fixability at least as well as the hand one (mean epsilon^2 difference
    over tasks >= -margin), within budget. Superiority (bootstrap lower bound > 0) is reported, not required."""
    rule = cfg["rule"]
    fx = {ds: r["fixability"] for ds, r in results.items() if "error" not in r and r.get("fixability")}
    complete = len(fx) == len(cfg["datasets"])
    mean_diff = sum(v["diff"] for v in fx.values()) / max(1, len(fx))
    clauses = {
        "complete": complete,
        "non_inferior": complete and mean_diff >= -rule["margin"],
        "cost": cost <= rule["max_cost_usd"],
    }
    return {
        "per_dataset": {ds: {k: v[k] for k in ("eta2_lm", "eta2_hand", "diff", "diff_ci")} for ds, v in fx.items()},
        "mean_diff": round(mean_diff, 4),
        "clauses": clauses,
        "decision": "ACCEPT" if all(clauses.values())
        else "REJECT (" + ", ".join(k for k, v in clauses.items() if not v) + ")",
    }  # fmt: skip


def main(cfg: dict, tag: str) -> None:
    from concurrent.futures import ThreadPoolExecutor

    t0 = time.time()
    out = Path("runs/sig")
    results: dict[str, dict] = {}

    def one(ds: str) -> None:
        try:
            results[ds] = run_dataset(cfg, tag, ds, out / ds)
        except Exception as e:  # one dataset failing still reports the others
            results[ds] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}

    with ThreadPoolExecutor(len(cfg["datasets"])) as ex:
        list(ex.map(one, cfg["datasets"]))
    cost = sum(r.get("cost_usd", 0.0) for r in results.values())
    verdict = analyze(cfg, results, cost)
    summary = {"node": cfg["node"], "question": cfg["question"], "results": results, "verdict": verdict,
               "cost_usd": round(cost, 5), "wall_s": round(time.time() - t0)}  # fmt: skip
    Path("summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print("=== GLITCHMAP SCREEN RESULT ===")
    print(f"node {cfg['node']}  mode signatures  model {cfg['diagnostic_model']}")
    for ds in cfg["datasets"]:
        r = results[ds]
        if "error" in r:
            print(f"{ds}: {r['error']}")
            continue
        print(
            f"{ds}: {r['n']} runs; half A {r['fail_a']} failed / {r['pass_a']} passed (induction), half B "
            f"{r['fail_b']} / {r['pass_b']} (certification)"
        )
        print(
            f"  proposed {r['proposed']}, executable {r['executable']}, certified {r['certified']}, selected "
            f"{len(r['selected'])}: coverage of B failures {100 * r['coverage_b']:.1f} % (hand set "
            f"{100 * r['hand_coverage_b']:.1f} %), union false fire on B passes "
            f"{100 * r['selected_false_fire_b']:.1f} %"
        )
        for s in r["signatures"]:
            if s["name"] in r["selected"]:
                print(
                    f"    [{s['name']}] cov {100 * s['coverage']:.1f} % ff {100 * s['false_fire']:.1f} % "
                    f"lift lo {100 * s['lift_ci'][0]:+.1f} pp :: {s['expr'][:160]}"
                )
        for n, v in r["recovery"].items():
            print(f"    hand '{n}'{' (major)' if v['major'] else ''}: best Jaccard {v['jaccard']:.2f} ({v['best']})")
        fx = r.get("fixability")
        if fx:
            print(f"  fixability on {fx['n_rows']} half-B failures x saved GEPA runs ({fx['n_pairs']} pairs): eps2 LM "
                  f"{fx['eta2_lm']:.3f}  hand {fx['eta2_hand']:.3f}  diff {fx['diff']:+.3f} "
                  f"[{fx['diff_ci'][0]:+.3f}, {fx['diff_ci'][1]:+.3f}]")  # fmt: skip
            for who in ("modes_lm", "modes_hand"):
                parts = [f"{k[:40]} {100 * v['best_solves']:.0f}% (n {v['n_pairs']})" for k, v in fx[who].items()]
                print(f"    {who[6:]}: " + "; ".join(parts))
        print(f"  cost ${r['cost_usd']}")
    print(f"verdict: {json.dumps(verdict)}")
    print(f"cost ${summary['cost_usd']}  wall {summary['wall_s'] / 60:.1f} min")
    print("=== END ===")
