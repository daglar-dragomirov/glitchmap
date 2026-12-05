"""Re-derive N2's paired null (child repair vs a re-read of the parent) from the saved proposals (no model call).

Data: docs/round-n-data/n2/<task>/proposals.jsonl (run 1992c0e7). Run: uv run python docs/round-n-data/n2/reproduce.py
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "experiments" / "screens"))
sys.path.insert(0, str(HERE.parents[2] / "experiments" / "xm"))
sys.path.insert(0, str(HERE.parents[2] / "src"))
import repair  # noqa: E402

for ds in ("hotpot", "hover"):
    recs = [json.loads(x) for x in (HERE / ds / "proposals.jsonl").read_text(encoding="utf-8").splitlines() if x]
    got = repair.paired_null(recs)
    saved = json.loads((HERE / ds / "result.json").read_text(encoding="utf-8"))["null"]
    for c in ("dead", "hard", "easy"):
        print(f"{ds:7s} {c:5s} re-derived d {got[c]['d_pp']:+6.2f} {got[c]['d_ci95']}   saved d {saved[c]['d_pp']:+6.2f}")
