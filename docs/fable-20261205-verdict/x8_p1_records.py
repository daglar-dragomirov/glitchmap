"""X8: what P1 (run 323267fc) saved per proposal, and what it implies for a null arm. No model call."""
import json
from collections import Counter, defaultdict
from pathlib import Path
R = Path(__file__).resolve().parent.parent / "fable-20261205-inputs" / "round" / "323267fc" / "runs" / "repair"
for ds in ("hotpot", "hover"):
    d = json.loads((R / ds / "result.json").read_text(encoding="utf-8"))
    print(f"=== {ds}: keys {list(d.keys())}")
    for k, v in d.items():
        if isinstance(v, list) and v:
            print(f"   {k}: list of {len(v)}; first: {json.dumps(v[0])[:700]}")
        elif isinstance(v, dict):
            print(f"   {k}: {json.dumps(v)[:500]}")
        else:
            print(f"   {k}: {str(v)[:200]}")
