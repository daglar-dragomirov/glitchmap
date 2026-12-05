"""Y7: how many candidate reads per row stand behind N1's history tier (fatejudge.row_rates' filter)? No model call."""
import gzip
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "screens"))
import fatejudge as fj  # noqa: E402

data = REPO / "docs" / "fable-20261204" / "data"
raw = json.load(gzip.open(data / "gepa_matrices.json.gz", "rt"))
meta = json.loads((data / "run_meta.json").read_text(encoding="utf-8"))
labels = json.loads((data / "labels.json").read_text(encoding="utf-8"))
for ds in ("hotpot", "hover", "ifbench"):
    n = runs = 0
    provs = []
    for o in raw:
        if "error" in o:
            continue
        name = o["path"].split("/repo/runs/")[1].replace("/gepa_state.bin", "")
        bench = labels.get(name) or next((b for k, b in fj.BY_NAME if k in name), None)
        w = meta.get(name, {}).get("w", "glm-5.3-flash" if name.startswith("loop/") else "?")
        subs = o["subs"]
        if bench != fj.BENCH[ds] or "glm" not in (w or "") or "agent" in name or "rider" in name:
            continue
        if len(subs) < 8 or any(len(s) != 300 or any(x is None for x in s) for s in subs):
            continue
        n += len(subs)
        runs += 1
        provs.append(meta.get(name, {}).get("p", "?"))
    print(f"{ds}: {runs} runs, {n} candidate reads per row; providers {sorted(set(provs))}")
