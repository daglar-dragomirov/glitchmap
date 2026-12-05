"""Peek at the exact-replication (GEPA team's pipeline, GLM) judge cache and run log. No model call."""
import json
from collections import Counter
from pathlib import Path
R = Path(__file__).resolve().parent.parent / "rethink-replays" / "data" / "replica"
def short(o, n=700):
    s = json.dumps(o, ensure_ascii=False, default=str)
    return s[:n] + ("..." if len(s) > n else "")
for seed in ("seed1", "seed2", "seed3"):
    L = [json.loads(x) for x in (R / f"ifbench-taxonomy-{seed}" / "judge_cache.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    occ = [len(x["occurrences"]) for x in L]
    print(seed, "judged", len(L), "with >=1 occurrence", sum(o > 0 for o in occ), "occurrences", sum(occ), "distinct traces", len({x["trace_id"] for x in L}), "distinct candidates", len({x["candidate_key"] for x in L}))
    c = Counter(o.get("code") or o.get("code_id") or str(list(o.keys())) for x in L for o in x["occurrences"])
    print("   codes:", c.most_common(12))
ex = next(x for x in L if x["occurrences"])
print(short(ex, 1500))
rl = json.loads((R / "ifbench-taxonomy-seed1" / "run_log.json").read_text(encoding="utf-8"))
print(type(rl).__name__, len(rl), (list(rl.keys())[:30] if isinstance(rl, dict) else short(rl[0], 1500)))
if isinstance(rl, dict):
    for k, v in rl.items():
        print("  ", k, ":", short(v, 400))
st = json.loads((R / "ifbench-taxonomy-seed1" / "state.json").read_text(encoding="utf-8"))
print("state keys:", list(st.keys()))
print(short(st.get("full_program_trace", [None])[1], 1200))
tax = json.loads((R / "taxonomy" / "ifbench-auto-v1" / "taxonomy.json").read_text(encoding="utf-8"))
man = json.loads((R / "taxonomy" / "ifbench-auto-v1" / "manifest.json").read_text(encoding="utf-8"))
print("replica taxonomy codes:", len(tax.get("codes", [])), "manifest:", short(man, 1200))
