"""R8 (secondary). The bar a failure-mode detector must clear at inference time (MORPHEN DEV rows, GEPA cells).

A detector on the program's output decides per item whether the reviewer form runs. Label-free plain alternative
already in the saved rows: a second, differently optimized program on the same item; flag = the two answers differ
(one more cheap program call). Reported: flag rate (= reviewer calls), recall on the program's failures, accuracy of
"reviewer only when flagged", against the program, the always-on reviewer, and a perfect failure detector; and what a
detector with the recall of GLITCHMAP's certified modes (their coverage of failures, at best 63 %) would reach if it
never raised a false flag.
No model call.
"""

from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, mean

ROWS = Path(r"C:\projects\PeachTrees\research\results\rows-dev-cells.jsonl.gz")
rows = [json.loads(line) for line in gzip.open(ROWS, "rt", encoding="utf-8")]
by = defaultdict(dict)
for r in rows:
    if r["role"] == "DEV":
        by[(r["ds"], r["uid"])][r["opt"]] = r
res = {}
print("benchmark   n    program  reviewer always   flag rate  recall on failures  cascade (2nd program)  perfect detector  detector at 63 % recall, no false flags")
for ds in sorted({d for d, _ in by}):
    rec = []
    for (d, uid), opts in by.items():
        if d != ds or "gepa" not in opts:
            continue
        partner = opts.get("mipro") or opts.get("simba")
        a = opts["gepa"]
        if partner is None or "assembled" not in a["scores"] or "rigid" not in a["scores"]:
            continue
        ka, kb = a["keys"].get("rigid"), partner["keys"].get("rigid")
        flag = (not ka) or (not kb) or ka != kb
        rec.append((a["scores"]["rigid"], a["scores"]["assembled"], flag))
    if len(rec) < 50:
        continue
    n = len(rec)
    prog = mean(r for r, _, _ in rec)
    rev = mean(s for _, s, _ in rec)
    flag_rate = mean(1.0 if f else 0.0 for _, _, f in rec)
    fails = [(r, s, f) for r, s, f in rec if r < 1.0]
    recall = mean(1.0 if f else 0.0 for _, _, f in fails) if fails else float("nan")
    casc = mean(s if f else r for r, s, f in rec)
    perfect = mean(s if r < 1.0 else r for r, s, _ in rec)
    gain_on_fail = sum(s - r for r, s, _ in fails) / n
    at63 = prog + 0.63 * gain_on_fail
    print(f"{ds:<10} {n:>4}   {100 * prog:5.1f}     {100 * rev:5.1f}           {100 * flag_rate:5.1f} %        {100 * recall:5.1f} %              {100 * casc:5.1f}              {100 * perfect:5.1f}              {100 * at63:5.1f} (reviewer on {100 * 0.63 * len(fails) / n:.0f} % of items)")
    res[ds] = dict(n=n, program=prog, reviewer=rev, flag_rate=flag_rate, recall=recall, cascade=casc, perfect=perfect, at63=at63, fail_rate=len(fails) / n)
(OUT / "r8.json").write_text(json.dumps(res, indent=1))
