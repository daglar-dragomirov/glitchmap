"""E8c (docs/SCREENS.md E8c): E8b's rule on a third MAST-Data configuration, AG2 / OlympiadBench / GPT-4o, plus a
descriptive look at HyperAgent / SWE-bench Lite. $0, no model call.

Why: E8b's MAST-DIAGNOSTIC verdict rests on one mode (1.4, 14 fail / 1 pass fire) and is lost on the first trace per
task. D6 left AG2 / Olympiad out because its answers are expressions. This scores them with math-verify and asks
whether any MAST mode, 1.4 in particular, certifies on another system, model and benchmark.

Data (neither is copied into this public repository; only aggregates are):
- MAST-Data (Cemri et al., arXiv 2503.13657; Hugging Face mcemri/MAD, MAD_full_dataset.json): AG2 / Olympiad /
  GPT-4o, 206 traces, one binary label per MAST mode ("1.1" ... "3.3") from the authors' o1 annotator.
- OlympiadBench (He et al., ACL 2024; Hugging Face Hothan/OlympiadBench, config OE_TO_maths_en_COMP, 675 problems with
  final_answer), saved as <data>/OlympiadBench/OE_TO_maths_en_COMP.parquet.
- SWE-bench experiments, evaluation/lite/20240925_hyperagent_lite1/results/results.json (resolved instance ids), saved
  as <data>/SWEbench/hyperagent_lite1_results.json. Whether MAST's 30 HyperAgent traces come from this very submission
  is not documented, so HyperAgent is descriptive only and outside every verdict.

Outcome (Olympiad): the trace is matched to its problem (the first 60 alphanumeric characters of the OlympiadBench
question, lower-cased, found in the trace's alphanumeric text; several distinct keys -> excluded as ambiguous; none ->
excluded as unmatched). The prediction is the last non-empty \\boxed{...} in the trace (balanced braces). No boxed
answer -> fail (the run ended without an answer). Pass iff math_verify.verify(parse(gold), parse(prediction)); a gold
answer math-verify cannot parse -> excluded and counted.

Rule (fixed before outcomes were computed; docs/SCREENS.md E8c): E8b's verdict function unchanged (E8's verdict,
HUMAN- renamed MAST-), modes as codes, test-retest waived:
  MAST-DIAGNOSTIC   at least one mode certified (lift lower bound > 0, pass-fire <= 5 %, >= 8 fires)
  MAST-DESCRIPTIVE  none certified, any-mode pass-fire >= 15 % with bootstrap lower bound >= 10 %
  MIXED             otherwise
NO ANSWER if fewer than 15 passing or 15 failing matched traces.
Replication of E8b's one certified mode, read off the same run: 1.4 REPLICATES if certified here; NOT REPLICATED if
it has >= 8 fires here and is not certified; UNTESTABLE if fewer than 8 fires.
Reported with it (not part of the verdict): per-mode pass-fire and lift; AUC of the number of modes; the same verdict
on answer_type == Numerical only; a scorer audit (20 seeded matched traces, prediction vs gold, read by hand after the
run; the number of disagreements is reported, nothing is re-scored).

    uv run --project . python docs/round-r-data/e8c_olympiad.py power
    uv run --project . --with pandas --with pyarrow --with math-verify \
        python docs/round-r-data/e8c_olympiad.py run <e8 data dir>
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e8_trail import Rollout, _auc
from e8b_mast import MODES, _v

N_TRACES = 206


def power(n_sims: int = 200) -> None:
    """206 traces, three plausible AG2 / GPT-4o OlympiadBench pass rates (outcomes unknown when this ran)."""
    scen = {
        "diagnostic": [(0.02, 0.25)] + [(0.30, 0.40)] * 13,
        "descriptive": [(0.30, 0.40)] * 14,
        "null-clean": [(0.005, 0.02)] * 14,
    }
    for rate in (0.15, 0.30, 0.45):
        n_pass = round(N_TRACES * rate)
        for name, cats in scen.items():
            cnt: dict[str, int] = {}
            for s in range(n_sims):
                rng = random.Random(f"e8c:{name}:{rate}:{s}")
                rs = []
                for i in range(N_TRACES):
                    p = i < n_pass
                    codes = [MODES[k] for k, (pp, ff) in enumerate(cats) if rng.random() < (pp if p else ff)]
                    rs.append(Rollout(i, p, codes, codes))
                v = _v(rs, seed=s, n_boot=200)["verdict"]
                cnt[v] = cnt.get(v, 0) + 1
            print(
                f"pass rate {rate:.2f} ({n_pass} pass)  {name:11s}",
                {k: round(v / n_sims, 3) for k, v in sorted(cnt.items())},
            )


def _alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _last_boxed(t: str) -> str | None:
    t = t.replace("\\\\", "\\")
    out = None
    for m in re.finditer(r"\\boxed\{", t):
        i, depth = m.end(), 1
        while i < len(t) and depth:
            depth += {"{": 1, "}": -1}.get(t[i], 0)
            i += 1
        s = t[m.end() : i - 1].strip()
        if depth == 0 and s:
            out = s
    return out


def _modes(x: dict) -> list[str]:
    a = x["mast_annotation"]
    a = json.loads(a) if isinstance(a, str) else a
    return sorted(k for k in MODES if int(a.get(k) or 0))


def _verdict_block(out: list[dict]) -> dict:
    rs = [Rollout(i, o["passed"], o["modes"], o["modes"]) for i, o in enumerate(out)]
    v = _v(rs)
    v["auc_n_modes"] = _auc([len(o["modes"]) for o in out], [int(not o["passed"]) for o in out])
    return v


def run(data: Path) -> None:
    import pandas as pd
    from math_verify import parse, verify

    mad = json.loads((data / "MAST" / "MAD_full_dataset.json").read_text(encoding="utf-8"))
    ob = pd.read_parquet(data / "OlympiadBench" / "OE_TO_maths_en_COMP.parquet")
    keys = [(int(r.id), _alnum(str(r.question))[:60], ", ".join(r.final_answer), str(r.answer_type))
            for r in ob.itertuples()]  # fmt: skip
    rows = [x for x in mad if x["mas_name"] == "AG2" and x["benchmark_name"] == "Olympiad"]
    out, skipped = [], {"unmatched": 0, "ambiguous": 0, "gold_unparsed": 0, "no_boxed_scored_fail": 0}
    for x in rows:
        t = x["trace"]["trajectory"] if isinstance(x["trace"], dict) else str(x["trace"])
        flat = _alnum(t.replace("\\n", " "))
        hits = [k for k in keys if k[1] and k[1] in flat]
        if not hits:
            skipped["unmatched"] += 1
            continue
        if len({h[2] for h in hits}) > 1:
            skipped["ambiguous"] += 1
            continue
        pid, _, gold, atype = hits[0]
        g = parse(gold, parsing_timeout=None)
        if not g:
            skipped["gold_unparsed"] += 1
            continue
        pred = _last_boxed(t)
        if pred is None:
            skipped["no_boxed_scored_fail"] += 1
            ok = False
        else:
            ok = bool(verify(g, parse(f"${pred}$", parsing_timeout=None), timeout_seconds=None))
        out.append({"pid": pid, "atype": atype, "gold": gold, "pred": pred, "passed": ok, "modes": _modes(x)})
    res: dict = {"traces": len(rows), "matched": len(out), "skipped": skipped}
    res["primary"] = _verdict_block(out)
    c14 = res["primary"].get("codes", {}).get("1.4")
    fires14 = (c14["fires_fail"] + c14["fires_pass"]) if c14 else 0
    res["replication_1_4"] = (
        "REPLICATES" if c14 and c14["certified"] else "NOT REPLICATED" if fires14 >= 8 else "UNTESTABLE"
    )
    res["replication_1_4_fires"] = {"fail": c14["fires_fail"], "pass": c14["fires_pass"]} if c14 else None
    num = [o for o in out if o["atype"] == "Numerical"]
    nv = _verdict_block(num)
    res["numerical_only"] = {k: v for k, v in nv.items() if k != "codes"} | {"n": len(num)}
    rng = random.Random("e8c-audit")
    res["audit_sample"] = [
        {"pid": o["pid"], "gold": o["gold"], "pred": o["pred"], "passed": o["passed"]}
        for o in rng.sample(out, min(20, len(out)))
    ]
    res["hyperagent"] = _hyperagent(mad, data)
    print(json.dumps(res, indent=1, ensure_ascii=False))


def _hyperagent(mad: list[dict], data: Path) -> dict:
    p = data / "SWEbench" / "hyperagent_lite1_results.json"
    if not p.exists():
        return {"skipped": "no results file"}
    r = json.loads(p.read_text(encoding="utf-8"))
    resolved = set(r.get("resolved", r.get("resolved_ids", [])))
    out = []
    for x in mad:
        if x["mas_name"] != "HyperAgent":
            continue
        m = re.search(r"instance_id:\s*(\S+)", x["trace"]["trajectory"])
        if m:
            out.append({"passed": m.group(1) in resolved, "modes": _modes(x)})
    n_pass = sum(o["passed"] for o in out)
    pf = sum(bool(o["modes"]) for o in out if o["passed"]) / max(1, n_pass)
    ff = sum(bool(o["modes"]) for o in out if not o["passed"]) / max(1, len(out) - n_pass)
    return {"n": len(out), "n_pass": n_pass, "pass_fire_any": round(pf, 4), "fail_fire_any": round(ff, 4),
            "auc_n_modes": _auc([len(o["modes"]) for o in out], [int(not o["passed"]) for o in out])}  # fmt: skip


if __name__ == "__main__":
    if sys.argv[1] == "power":
        power(int(sys.argv[2]) if len(sys.argv) > 2 else 200)
    else:
        run(Path(sys.argv[2]))
