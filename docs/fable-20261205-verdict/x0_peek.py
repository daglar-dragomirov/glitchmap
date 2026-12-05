"""Peek at the local data files (structure only). No model call."""
import gzip, json, sys
from pathlib import Path
D = Path(__file__).resolve().parent.parent / "fable-20261204" / "data"
g = json.load(gzip.open(D / "g3g4.json.gz", "rt"))
def show(o, depth=0, maxd=3):
    pad = "  " * depth
    if isinstance(o, dict):
        for k, v in list(o.items())[:25]:
            if isinstance(v, (dict, list)):
                print(f"{pad}{k}: {type(v).__name__}[{len(v)}]")
                if depth < maxd: show(v, depth + 1, maxd)
            else:
                print(f"{pad}{k}: {str(v)[:80]}")
    elif isinstance(o, list) and o:
        print(f"{pad}[0]: {type(o[0]).__name__} {str(o[0])[:120] if not isinstance(o[0], (dict, list)) else ''}")
        if isinstance(o[0], (dict, list)) and depth < maxd: show(o[0], depth + 1, maxd)
show(g)
T = Path(__file__).resolve().parent.parent.parent / "experiments" / "screens" / "data"
for f in ("taskmap_hotpot_p1.json", "taskmap_hotpot_p2.json", "taskmaps_report.json", "a1_labels.json", "gepa_fates.json"):
    o = json.loads((T / f).read_text())
    print("=====", f)
    show(o, 0, 2)
