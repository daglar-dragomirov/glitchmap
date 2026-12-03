"""G5 follow-up replay ($0): how fixable is each certified predicate's failure, in saved GEPA runs?

Inputs: the G5 run's summary.json (path as argv[1]); the base-program traces (results/xm-20261130/tax); the saved
GEPA states of the rethink report (docs/rethink-replays/data/{glm,luna}/runs/<ds>/*/gepa/state.json). The taxonomy
traces are PARETO[100:300] in order, i.e. GEPA validation ids 100..299 (as in r2).

For every selected predicate (LM) and every hand signature: on the base program's failed rows where it fires, the
share that the best program of each saved run solves, and the share that no candidate of any run ever solves.
Descriptive, not part of G5's decision rule.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments" / "screens"))
sys.path.insert(0, str(REPO / "docs" / "rethink-replays"))

import sigscreen as S  # noqa: E402
from common import DATA, mean, val_vec  # noqa: E402

from glitchmap.signatures import Signature  # noqa: E402


def states_for(ds: str) -> list[dict]:
    out = []
    for stand in ("glm", "luna"):
        for d in sorted((DATA / stand / "runs" / ds).glob("*")):
            p = d / "gepa" / "state.json"
            if p.exists():
                out.append(json.loads(p.read_text(encoding="utf-8")))
    return out


def fate(fired_ids: list[int], states: list[dict]) -> dict:
    best_s, any_s = [], []
    for st in states:
        n = len(st["prog_candidate_val_subscores"])
        vecs = [val_vec(st, j) for j in range(n)]
        best = max(range(n), key=lambda j: mean(vecs[j].values()))
        for v in fired_ids:
            if v not in vecs[0] or vecs[0][v] >= 1.0:
                continue  # the seed did not fail this row in that run
            best_s.append(1.0 if vecs[best].get(v, 0.0) >= 1.0 else 0.0)
            any_s.append(1.0 if max(x.get(v, 0.0) for x in vecs) >= 1.0 else 0.0)
    return {"n_pairs": len(best_s), "best_solves": mean(best_s) if best_s else None,
            "nobody_solves": 1 - mean(any_s) if any_s else None}  # fmt: skip


def main() -> None:
    summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = {}
    for ds, res in summary["results"].items():
        if "error" in res:
            continue
        recs, scores, _ = S.load(REPO / "results" / "xm-20261130" / "tax" / ds / "glitchmap-traces.jsonl")
        fail_ids = [100 + i for i, s in enumerate(scores) if s < 1.0]
        fails = [r for r, s in zip(recs, scores, strict=True) if s < 1.0]
        states = states_for(ds)
        sigs = [Signature(s["name"], s["expr"]) for s in res["signatures"] if s["name"] in res["selected"]]
        sigs += [Signature("hand: " + n, e, source="hand") for n, e, _ in S.HAND[ds]]
        print(f"{ds}: {len(fails)} base failures, {len(states)} saved GEPA runs")
        out[ds] = {}
        for sg in sigs:
            fires, _ = sg.fire(fails)
            ids = [v for v, f in zip(fail_ids, fires, strict=True) if f]
            f = fate(ids, states)
            out[ds][sg.name] = {"share": len(ids) / max(1, len(fails)), **f}
            bs = "-" if f["best_solves"] is None else f"{100 * f['best_solves']:.0f} %"
            ns = "-" if f["nobody_solves"] is None else f"{100 * f['nobody_solves']:.0f} %"
            print(f"  {sg.name[:60]:<60} share {100 * len(ids) / max(1, len(fails)):5.1f} %  best solves {bs:>6}  "
                  f"nobody solves {ns:>6}")  # fmt: skip
    (REPO / "docs" / "rethink-replays" / "out" / "g5_fixability.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
