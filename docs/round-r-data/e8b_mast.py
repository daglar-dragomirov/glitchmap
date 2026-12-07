"""E8b (docs/SCREENS.md E8b): the referee on a second public corpus, MAST-Data's Magentic-One GAIA traces, labelled
with MAST's own 14 failure modes. $0, no model call.

Data: MAST-Data (Cemri et al., "Why Do Multi-Agent LLM Systems Fail?", arXiv 2503.13657; Hugging Face mcemri/MAD,
MAD_full_dataset.json). Its Magentic split: 195 Magentic-One (GPT-4o) traces on GAIA, each with a binary label for the
14 MAST modes (keys "1.1" ... "3.3") from the authors' LLM annotator, which the authors validated against human
annotators. The same 14 modes are those E5 applied score-blind with GPT-6 Luna.
Outcome: MAST-Data carries none. It is recovered as in E8: the trace is matched to its GAIA validation question
(first 80 characters of the question, whitespace-normalised) and the last "FINAL ANSWER:" line is scored with GAIA's
scorer (question_scorer in e8_trail.py). A matched trace with no final answer is scored as given no answer (fail).
Neither data set is copied into this repository (public); only aggregate numbers are.

Rule (fixed before outcomes were computed; docs/SCREENS.md E8b): E8's verdict function unchanged, modes as codes,
test-retest waived (one annotation per trace):
  MAST-DIAGNOSTIC   at least one mode certified (lift lower bound > 0, pass-fire <= 5 %, >= 8 fires)
  MAST-DESCRIPTIVE  none certified, any-mode pass-fire >= 15 % with bootstrap lower bound >= 10 %
  MIXED             otherwise
NO ANSWER if fewer than 15 passing or 15 failing matched traces.
Reported with it (not part of the verdict): per-mode pass-fire and lift; AUC of the number of modes; the same verdict
on the first trace per GAIA task (27 tasks appear more than once).

    uv run --project . python docs/round-r-data/e8b_mast.py power
    uv run --project . --with pandas --with pyarrow python docs/round-r-data/e8b_mast.py run <e8 data dir>
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e8_trail import Rollout, _auc, question_scorer, verdict

MODES = [f"{a}.{b}" for a, n in ((1, 5), (2, 6), (3, 3)) for b in range(1, n + 1)]
FINAL = re.compile(r"FINAL ANSWER:\s*(.*?)\s*(?:\\n|\n|\"|$)")


def _v(rs: list[Rollout], **kw) -> dict:
    out = verdict(rs, **kw)
    out["verdict"] = out["verdict"].replace("HUMAN-", "MAST-")
    return out


def power(n_sims: int = 200) -> None:
    """170 matched traces, three plausible Magentic-One GAIA pass rates (outcomes unknown when this ran), 14 modes;
    per scenario (true pass-fire, true fail-fire) per mode."""
    scen = {
        "diagnostic": [(0.02, 0.25)] + [(0.30, 0.40)] * 13,  # one real failure detector among descriptive modes
        "descriptive": [(0.30, 0.40)] * 14,  # modes fire on passing runs too (the paper's thesis)
        "null-clean": [(0.005, 0.02)] * 14,  # annotator marks almost nothing anywhere
    }
    for rate in (0.25, 0.35, 0.45):
        n_pass = round(170 * rate)
        for name, cats in scen.items():
            cnt: dict[str, int] = {}
            for s in range(n_sims):
                rng = random.Random(f"e8b:{name}:{rate}:{s}")
                rs = []
                for i in range(170):
                    p = i < n_pass
                    codes = [MODES[k] for k, (pp, ff) in enumerate(cats) if rng.random() < (pp if p else ff)]
                    rs.append(Rollout(i, p, codes, codes))
                v = _v(rs, seed=s, n_boot=200)["verdict"]
                cnt[v] = cnt.get(v, 0) + 1
            print(
                f"pass rate {rate:.2f} ({n_pass} pass)  {name:11s}",
                {k: round(v / n_sims, 3) for k, v in sorted(cnt.items())},
            )


def run(data: Path) -> None:
    import pandas as pd

    meta = pd.read_parquet(data / "GAIA" / "2023" / "validation" / "metadata.parquet")
    qs = [(r.task_id, " ".join(str(r.Question).split()), str(r._4)) for r in meta.itertuples()]  # _4 = Final answer
    rows = [x for x in json.loads((data / "MAST" / "MAD_full_dataset.json").read_text(encoding="utf-8"))
            if x["mas_name"] == "Magentic" and x["benchmark_name"] == "GAIA"]  # fmt: skip
    out, skipped = [], {"no_question": 0, "ambiguous": 0, "no_final_answer_scored_fail": 0}
    for x in rows:
        t = x["trace"] if isinstance(x["trace"], str) else json.dumps(x["trace"])
        flat = " ".join(t.replace("\\n", " ").split())
        hits = [(tid, gt) for tid, q, gt in qs if q[:80] in flat]
        if not hits:
            skipped["no_question"] += 1
            continue
        if len({gt for _, gt in hits}) > 1:
            skipped["ambiguous"] += 1
            continue
        fa = FINAL.findall(t)
        if not fa:
            skipped["no_final_answer_scored_fail"] += 1
        a = x["mast_annotation"]
        a = json.loads(a) if isinstance(a, str) else a
        out.append({"task": hits[0][0], "passed": bool(fa) and question_scorer(fa[-1], hits[0][1]),
                    "modes": sorted(k for k in MODES if int(a.get(k, 0)))})  # fmt: skip
    res: dict = {"traces": len(rows), "matched": len(out), "skipped": skipped}
    rs = [Rollout(i, o["passed"], o["modes"], o["modes"]) for i, o in enumerate(out)]
    res["primary"] = _v(rs)
    res["primary"]["auc_n_modes"] = _auc([len(o["modes"]) for o in out], [int(not o["passed"]) for o in out])
    seen, first = set(), []
    for o in out:
        if o["task"] not in seen:
            seen.add(o["task"])
            first.append(o)
    fv = _v([Rollout(i, o["passed"], o["modes"], o["modes"]) for i, o in enumerate(first)])
    res["first_per_task"] = {k: v for k, v in fv.items() if k != "codes"}
    res["first_per_task"]["n"] = len(first)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "power":
        power(int(sys.argv[2]) if len(sys.argv) > 2 else 200)
    else:
        run(Path(sys.argv[2]))
