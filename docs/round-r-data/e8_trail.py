"""E8 (docs/GLITCHMAP-VENUE-FABLE-20261206.md; docs/SCREENS.md E8): the referee on a public corpus with HUMAN failure
labels. $0, no model call.

Data: TRAIL (Deshpande et al., arXiv 2505.08638; Hugging Face PatronusAI/TRAIL, gated, MIT with the card's terms: no
redistribution outside private repositories, evaluation only). Its GAIA split: 117 smolagents traces, each annotated by
humans with error categories (TRAIL's taxonomy: reasoning, planning and coordination, system execution) and an impact.
Outcome: TRAIL carries none. It is recovered by matching the trace to its GAIA validation question (gated
gaia-benchmark/GAIA, 2023/validation/metadata.parquet) and scoring the agent's final answer (the output of the
top-level CodeAgent.run span) with GAIA's own scorer (question_scorer, re-implemented below as published).
Neither data set is copied into this repository (public); only aggregate numbers are.

Codes: per trace, the set of TRAIL categories annotated on it (primary); HIGH-impact categories only (reported).
Referee: glitchmap.referee with R2's settings; TRAIL has one annotation per trace, so test-retest (iii) is not testable
and is waived (codes_retest = codes); a code is certified on (i) lift lower bound > 0, (ii) pass-fire <= 5 %, and
>= 8 fires.

Decision rule (fixed before outcomes were computed; docs/SCREENS.md E8):
  HUMAN-DIAGNOSTIC   at least one category is certified
  HUMAN-DESCRIPTIVE  no category certified, and any-category pass-fire >= 15 % with bootstrap lower bound >= 10 %
  MIXED              otherwise
NO ANSWER if fewer than 15 passing or 15 failing matched traces.

    uv run --project . python docs/round-r-data/e8_trail.py power
    uv run --project . --with pandas --with pyarrow python docs/round-r-data/e8_trail.py run <e8 data dir>
"""

from __future__ import annotations

import glob
import json
import os
import random
import re
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from glitchmap.referee import Rollout, referee  # noqa: E402

MAX_PASS_FIRE, MIN_FIRES, N_BOOT = 0.05, 8, 2000


# ---------------------------------------------------- GAIA's scorer (gaia-benchmark scorer.py, as published)
def _normalize_number_str(s: str) -> float:
    for c in ("$", "%", ","):
        s = s.replace(c, "")
    try:
        return float(s)
    except ValueError:
        return float("inf")


def _split_string(s: str, chars: tuple[str, ...] = (",", ";")) -> list[str]:
    return re.split(f"[{''.join(chars)}]", s)


def _normalize_str(s: str, remove_punct: bool = True) -> str:
    s = re.sub(r"\s", "", s).lower()
    return s.translate(str.maketrans("", "", string.punctuation)) if remove_punct else s


def _is_float(x) -> bool:
    try:
        float(x)
        return True
    except ValueError:
        return False


def question_scorer(model_answer, ground_truth: str) -> bool:
    model_answer = "None" if model_answer is None else str(model_answer)
    if _is_float(ground_truth):
        return _normalize_number_str(model_answer) == float(ground_truth)
    if any(c in ground_truth for c in (",", ";")):
        gt, ma = _split_string(ground_truth), _split_string(model_answer)
        if len(gt) != len(ma):
            return False
        return all(
            _normalize_number_str(m) == float(g)
            if _is_float(g)
            else _normalize_str(m, False) == _normalize_str(g, False)
            for m, g in zip(ma, gt, strict=True)
        )
    return _normalize_str(model_answer) == _normalize_str(ground_truth)


# ------------------------------------------------------------------------------------------------------------ rule
def verdict(rollouts: list[Rollout], seed: int = 0, n_boot: int = N_BOOT) -> dict:
    n_pass = sum(r.passed for r in rollouts)
    n_fail = len(rollouts) - n_pass
    if n_pass < 15 or n_fail < 15:
        return {"verdict": "NO ANSWER", "n_pass": n_pass, "n_fail": n_fail}
    rep = referee(rollouts, max_pass_fire=MAX_PASS_FIRE, min_kappa=0.0, min_fires=MIN_FIRES, n_boot=n_boot, seed=seed)
    passes = [int(bool(r.codes)) for r in rollouts if r.passed]
    rng = random.Random(seed)
    bs = sorted(sum(passes[rng.randrange(len(passes))] for _ in passes) / len(passes) for _ in range(n_boot))
    pf, lb = sum(passes) / len(passes), bs[int(0.025 * n_boot)]
    if rep.certified:
        v = "HUMAN-DIAGNOSTIC"
    elif pf >= 0.15 and lb >= 0.10:
        v = "HUMAN-DESCRIPTIVE"
    else:
        v = "MIXED"
    codes = {k: {"fires_fail": c.fires_fail, "fires_pass": c.fires_pass, "lift": round(c.lift, 4),
                 "lift_ci": [round(x, 4) for x in c.lift_ci], "pass_fire": round(c.pass_fire, 4),
                 "certified": c.certified} for k, c in rep.codes.items()}  # fmt: skip
    return {"verdict": v, "n_pass": n_pass, "n_fail": n_fail, "pass_fire_any": round(pf, 4),
            "pass_fire_any_lb": round(lb, 4), "fail_fire_any": round(rep.fail_fire_any, 4),
            "certified": rep.certified, "codes": codes}  # fmt: skip


# ------------------------------------------------------------------------------------------- power (before the run)
def power(n_sims: int = 200) -> None:
    """Scenarios at 99 matched traces and three plausible GAIA pass rates (outcomes unknown when this ran). Eight
    categories; per scenario (true pass-fire, true fail-fire) per category."""
    scen = {
        "diagnostic": [(0.02, 0.30)] + [(0.10, 0.25)] * 7,  # one real failure detector among descriptive codes
        "descriptive": [(0.20, 0.35)] * 8,  # experts mark errors on passing runs too (the paper's thesis)
        "null-clean": [(0.01, 0.03)] * 8,  # experts mark almost nothing on passes, nothing tracks failure
    }
    for rate in (0.25, 0.40, 0.55):
        n_pass = round(99 * rate)
        for name, cats in scen.items():
            cnt: dict[str, int] = {}
            for s in range(n_sims):
                rng = random.Random(f"{name}:{rate}:{s}")
                rs = []
                for i in range(99):
                    p = i < n_pass
                    codes = [f"K{k}" for k, (pp, ff) in enumerate(cats) if rng.random() < (pp if p else ff)]
                    rs.append(Rollout(i, p, codes, codes))
                v = verdict(rs, seed=s, n_boot=200)["verdict"]
                cnt[v] = cnt.get(v, 0) + 1
            print(
                f"pass rate {rate:.2f} ({n_pass} pass)  {name:11s}",
                {k: round(v / n_sims, 3) for k, v in sorted(cnt.items())},
            )


# ----------------------------------------------------------------------------------------------------------- run
def _final_answer(spans: list[dict]):
    def walk(sp, parent):
        for x in sp:
            if x["span_name"] == "CodeAgent.run" and parent == "answer_single_question":
                return x["span_attributes"].get("output.value")
            r = walk(x.get("child_spans") or [], x["span_name"])
            if r is not None:
                return r
        return None

    return walk(spans, None)


def run(data: Path) -> None:
    import pandas as pd

    meta = pd.read_parquet(data / "GAIA" / "2023" / "validation" / "metadata.parquet")
    qs = [(r.task_id, " ".join(str(r.Question).split()), str(r._4)) for r in meta.itertuples()]  # _4 = Final answer
    out, skipped = [], {"no_question": 0, "ambiguous": 0, "no_answer_span": 0}
    for f in sorted(glob.glob(str(data / "TRAIL" / "GAIA" / "*.json"))):
        raw = Path(f).read_text(encoding="utf-8")
        flat = " ".join(raw.replace("\\n", " ").split())
        hits = [(tid, gt) for tid, q, gt in qs if q[:80] in flat]
        if not hits:
            skipped["no_question"] += 1
            continue
        if len({gt for _, gt in hits}) > 1:
            skipped["ambiguous"] += 1
            continue
        ans = _final_answer(json.loads(raw)["spans"])
        if ans is None:
            skipped["no_answer_span"] += 1
            continue
        txt = (data / "TRAIL" / "processed_annotations_gaia" / os.path.basename(f)).read_text(encoding="utf-8")
        try:
            ann = json.loads(txt)
        except json.JSONDecodeError:  # a few TRAIL files carry trailing commas; drop them and count the repair
            ann = json.loads(re.sub(r",\s*([\]}])", r"\1", txt))
            skipped["json_repaired"] = skipped.get("json_repaired", 0) + 1
        errs = ann.get("errors") or []
        out.append({"passed": question_scorer(ans, hits[0][1]),
                    "cats": sorted({e["category"] for e in errs}),
                    "high": sorted({e["category"] for e in errs if str(e.get("impact")).upper() == "HIGH"}),
                    "n_errors": len(errs)})  # fmt: skip
    res = {"matched": len(out), "skipped": skipped}
    for key in ("cats", "high"):
        rs = [Rollout(i, o["passed"], o[key], o[key]) for i, o in enumerate(out)]
        res[key] = verdict(rs)
        ys = [int(not o["passed"]) for o in out]
        nerr = [o["n_errors"] for o in out]
        res[key]["auc_n_errors"] = _auc(nerr, ys) if key == "cats" else None
    res["mean_errors_pass"] = round(
        sum(o["n_errors"] for o in out if o["passed"]) / max(1, sum(o["passed"] for o in out)), 3
    )
    res["mean_errors_fail"] = round(
        sum(o["n_errors"] for o in out if not o["passed"]) / max(1, sum(not o["passed"] for o in out)), 3
    )
    print(json.dumps(res, indent=1))


def _auc(score, y):
    pos = [s for s, t in zip(score, y, strict=True) if t]
    neg = [s for s, t in zip(score, y, strict=True) if not t]
    if not pos or not neg:
        return float("nan")
    return round(sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg)), 4)


if __name__ == "__main__":
    if sys.argv[1] == "power":
        power(int(sys.argv[2]) if len(sys.argv) > 2 else 200)
    else:
        run(Path(sys.argv[2]))
