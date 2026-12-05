import json, hashlib
from pathlib import Path
R = Path(__file__).resolve().parent.parent / "rethink-replays" / "data" / "replica"
def short(o, n=900):
    s = json.dumps(o, ensure_ascii=False, default=str)
    return s[:n] + ("..." if len(s) > n else "")
d = R / "ifbench-taxonomy-seed1"
st = json.loads((d / "state.json").read_text(encoding="utf-8"))
for k in ("_keys", "evaluation_cache", "adapter_state", "best_outputs_valset", "list_of_named_predictors", "i", "total_num_evals", "num_full_ds_evals"):
    v = st.get(k)
    print(k, type(v).__name__, (len(v) if hasattr(v, "__len__") else v), short(v, 700))
cands = st["program_candidates"]
print("candidates", len(cands), short(cands[0], 300))
cache = [json.loads(x) for x in (d / "judge_cache.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
keys = [c["candidate_key"] for c in cache]
uniq = list(dict.fromkeys(keys))
print("distinct candidate keys in call order:", len(uniq))
# try a few hashes
def tries(c):
    yield "json_sorted", hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()
    yield "json", hashlib.sha256(json.dumps(c).encode()).hexdigest()
    yield "json_sorted_noascii", hashlib.sha256(json.dumps(c, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    yield "json_sep", hashlib.sha256(json.dumps(c, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    yield "repr_items", hashlib.sha256(repr(sorted(c.items())).encode()).hexdigest()
    yield "str", hashlib.sha256(str(c).encode()).hexdigest()
hit = {}
for i, c in enumerate(cands):
    for name, h in tries(c):
        if h in set(keys):
            hit[i] = (name, h)
print("hash matches:", {i: v[0] for i, v in hit.items()})
from collections import Counter
print("cache lines per candidate key (call order):", [(k[:8], keys.count(k)) for k in uniq])
log = json.loads((d / "run_log.json").read_text(encoding="utf-8"))
print("iterations", len(log), "parents:", [it["selected_program_candidate"] for it in log])
print(short(log[5], 1500))
summ = json.loads((d / "summary.json").read_text(encoding="utf-8")); print(short(summ, 2300))
