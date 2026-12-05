"""Peek at the saved AdaMAST artefacts (structure only). No model call."""
import json
from pathlib import Path
R = Path(__file__).resolve().parent.parent.parent
def short(o, n=260):
    s = json.dumps(o, ensure_ascii=False, default=str)
    return s[:n] + ("..." if len(s) > n else "")
for stand in ("xm-20261130", "xm-luna-20261202"):
    for ds in ("hotpot", "hover", "ifbench"):
        d = R / "results" / stand / "tax" / ds / "adamast"
        man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        tax = json.loads((d / "taxonomy.json").read_text(encoding="utf-8"))
        print("=====", stand, ds)
        print(" manifest:", short(man, 1500))
        print(" taxonomy keys:", list(tax.keys())[:20] if isinstance(tax, dict) else type(tax))
        if stand == "xm-20261130" and ds == "hotpot":
            for k, v in tax.items():
                print("   ", k, ":", short(v, 500))
p = R / "docs/rethink-replays/data/glm/runs/hotpot/adamast-s0/proposals.jsonl"
L = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
print("\nproposals.jsonl (adamast, glm, hotpot):", len(L)); print(" keys:", list(L[0].keys())); print(short(L[0], 2500))
p = R / "docs/rethink-replays/data/replica/ifbench-taxonomy-seed1/judge_cache.jsonl"
L = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
print("\njudge_cache.jsonl (replica seed1):", len(L)); print(" keys:", list(L[0].keys())); print(short(L[0], 2500))
p = R / "results/xm-20261130/tax/hotpot/adamast-traces.jsonl"
with p.open(encoding="utf-8") as fh:
    t = json.loads(fh.readline())
print("\nadamast-traces.jsonl keys:", list(t.keys())); print(short(t, 1200))
p = R / "results/xm-20261130/tax/hotpot/glitchmap-traces.jsonl"
with p.open(encoding="utf-8") as fh:
    t = json.loads(fh.readline())
print("\nglitchmap-traces.jsonl keys:", list(t.keys())); print(short(t, 1200))
