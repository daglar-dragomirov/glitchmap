"""A2: selection on PARETO without the item-defect rows found by A1 (no model call).

A1 labelled the PARETO rows no GLM candidate solves: on HotpotQA 30 of 36 are item defects (gold-format artefacts or
ill-posed items), on HoVer 2 of 21, on IFBench 3 of 3 (`data/a1_labels.json`, labels F and I). Does leaving them out of
the validation mean change which program GEPA returns?

  runs   every saved GLM GEPA state on the task with 300 PARETO rows (docs/fable-20261204/data, as build_taskmaps.py
         keeps them) plus this round's G3 plain baseline; per run, among candidates read on every row:
         pick_all = argmax of the mean over all rows (GEPA's rule), pick_clean = argmax over the non-defect rows
  dev    for the G3 plain runs, whose every candidate was read on DEV300 by P2 (dev_matrices.json), the DEV300 score
         of pick_all and pick_clean
Reported: share of runs whose returned program changes; DEV difference where available; the clean ceiling.

Decision rule (fixed before the run, docs/SCREENS.md A2): the defect list enters the evaluator (validate on the
clean rows) iff the returned program changes in >= 20 % of the saved runs of a task, or the DEV300 of the G3 plain
pick changes by >= 1 pp on a task; otherwise the defect list is reporting-only (ceiling, honest headroom).

Called by ps.py when node.json has "mode": "cleansel"; one subprocess per dataset.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def run_one(cfg: dict, tag: str, ds: str, out_root: Path) -> dict:
    import build_taskmaps as bt

    c = cfg["cleansel"]
    out = out_root / ds
    out.mkdir(parents=True, exist_ok=False)
    labels = json.loads((HERE / "data" / "a1_labels.json").read_text(encoding="utf-8"))[ds]
    defects = sorted(int(k) for k, (lab, _) in labels.items() if lab in ("F", "I"))
    n = 300
    clean = [k for k in range(n) if k not in set(defects)]

    def picks(vectors: list[list[float]]) -> tuple[int, int, float, float]:
        full = [i for i, v in enumerate(vectors) if len(v) == n and all(x is not None for x in v)]
        pa = max(full, key=lambda i: sum(vectors[i]) / n)
        pc = max(full, key=lambda i: sum(vectors[i][k] for k in clean) / len(clean))
        return pa, pc, sum(vectors[pa]) / n, sum(vectors[pc][k] for k in clean) / len(clean)

    rows = []
    if ds in bt.BENCH:
        for r in bt.runs():
            if not bt.keep(r, ds):
                continue
            pa, pc, va, vc = picks(r["subs"])
            rows.append({"run": f"{r['run']}:{r['name']}", "pick_all": pa, "pick_clean": pc, "changed": pa != pc,
                         "val_all": round(va, 4), "val_clean": round(vc, 4)})  # fmt: skip
    # this round's baseline (G3 plain), with P2's DEV300 matrix of every candidate
    st = pickle.load(open(c["g3_plain"][ds], "rb"))
    subs = st["prog_candidate_val_subscores"]
    vec = [[s.get(k) for k in range(n)] for s in subs]
    pa, pc, va, vc = picks(vec)
    dev = json.loads(Path(c["p2_dev_matrices"][ds]).read_text())["baseline"]
    d_all = sum(dev[str(pa)].values()) / len(dev[str(pa)])
    d_clean = sum(dev[str(pc)].values()) / len(dev[str(pc)])
    g3 = {"pick_all": pa, "pick_clean": pc, "changed": pa != pc, "val_all": round(va, 4), "val_clean": round(vc, 4),
          "dev_all": round(d_all, 4), "dev_clean": round(d_clean, 4),
          "d_dev_pp": round(100 * (d_clean - d_all), 2)}  # fmt: skip
    res = {
        "ds": ds,
        "defect_rows": len(defects),
        "clean_ceiling": round(len(clean) / n, 4),
        "saved_runs": len(rows),
        "changed_runs": sum(r["changed"] for r in rows),
        "changed_share": round(sum(r["changed"] for r in rows) / max(1, len(rows)), 4),
        "g3_plain": g3,
        "runs": rows,
    }
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(report(ds, res), flush=True)
    return res


def report(ds: str, r: dict) -> str:
    g = r["g3_plain"]
    return (f"{ds}: defect rows {r['defect_rows']} (clean ceiling {r['clean_ceiling']})  "
            f"saved runs {r['saved_runs']}, returned program changed in {r['changed_runs']} ({r['changed_share']})  "
            f"G3 plain: pick {g['pick_all']} -> {g['pick_clean']}, DEV {g['dev_all']} -> {g['dev_clean']} "
            f"(d {g['d_dev_pp']} pp)")  # fmt: skip


def analyze(cfg: dict, results: dict) -> dict:
    """Fixed decision rule (docs/SCREENS.md, A2)."""
    rule = cfg["cleansel"]["rule"]
    per, enter = {}, False
    for ds in cfg["datasets"]:
        r = results.get(ds)
        if not r or "error" in r:
            return {"per_dataset": per, "verdict": "NO ANSWER"}
        hit = r["changed_share"] >= rule["changed_share"] or abs(r["g3_plain"]["d_dev_pp"]) >= rule["dev_pp"]
        enter |= hit
        per[ds] = {"changed_share": r["changed_share"], "d_dev_pp": r["g3_plain"]["d_dev_pp"], "hit": hit}
    return {"per_dataset": per, "verdict": "DEFECTS ENTER THE EVALUATOR" if enter else "REPORTING ONLY"}


if __name__ == "__main__":
    print("run through ps.py (mode cleansel)", file=sys.stderr)
