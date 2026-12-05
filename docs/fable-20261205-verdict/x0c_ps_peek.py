"""Peek at the proposal-screen records (structure only)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rethink-replays"))
import common
for node, ds, muts, scores, cfg in common.ps_nodes():
    print("=====", node, ds, len(muts), len(scores))
    m0 = muts[0]
    for arm, ch in m0["children"].items():
        print("  arm", arm, {k: (str(v)[:90]) for k, v in ch.items() if k != "instruction"}, "| instr len", len(ch.get("instruction") or ""))
    print("  score keys sample:", [k for k in scores if k.startswith("M0:") or k.startswith("P")][:12])
