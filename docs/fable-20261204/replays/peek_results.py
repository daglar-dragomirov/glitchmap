"""Look at what the saved whole-run result.json files hold (DEV per item, best index)."""
import glob
import json
from pathlib import Path

D = Path(__file__).resolve().parent.parent.parent / "rethink-replays" / "data"
ps = sorted(glob.glob(str(D / "*" / "runs" / "*" / "*" / "result.json")))
r = json.load(open(ps[0]))
print(ps[0])
for k, v in r.items():
    if isinstance(v, dict):
        print("  ", k, "dict", list(v.keys())[:10])
    elif isinstance(v, list):
        print("  ", k, "list", len(v), str(v[:3])[:200])
    else:
        print("  ", k, str(v)[:200])
for p in ps:
    r = json.load(open(p))
    name = "/".join(Path(p).parts[-5:-1])
    print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if not isinstance(v, (dict, list)) and k not in ("commit",)})
