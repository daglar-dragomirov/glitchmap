"""Build the carried task maps for P1 and P2 from saved GEPA states (no model call).

Source: docs/fable-20261204/data/gepa_matrices.json.gz (every GEPA state on the research server, 2026-12-04) and
run_meta.json (task model and provider per run). Kept: HotpotQA and HoVer runs with GLM 5.3 Flash as the task model,
the standard program form (no "agent" forms), PARETO 300 as the validation set, and for the training role 150 FIT rows
(runs whose largest minibatch index points past 150 used another training split and are left out). The two G3 runs
(3a31316f, wafer/us) are GLM too.

Items are keyed as GEPA keys them in these runs: validation rows by their index in PARETO, training rows by their
index in FIT. An alignment check prints the correlation of per-row solve rates between the G3 plain run and all other
kept runs; it must be high if the indices mean the same rows.

Outputs (experiments/screens/data/):
  taskmap_<ds>_p1.json  training role only, WITHOUT the G3 plain run (P1 draws its parents from that run, so its
                        row classes must come from the other runs only)
  taskmap_<ds>_p2.json  validation and training roles, all kept runs (P2 is a new run after all of them)

Run: python experiments/screens/build_taskmaps.py   (from the repo root; numpy not needed)
"""

from __future__ import annotations

import gzip
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from glitchmap.taskmap import TaskMap  # noqa: E402

DATA = REPO / "docs" / "fable-20261204" / "data"
OUT = Path(__file__).resolve().parent / "data"
BENCH = {"hotpot": "hotpotqa", "hover": "hover"}


def runs():
    raw = json.load(gzip.open(DATA / "gepa_matrices.json.gz", "rt"))
    meta = json.loads((DATA / "run_meta.json").read_text(encoding="utf-8"))
    labels = json.loads((DATA / "labels.json").read_text(encoding="utf-8"))
    for o in raw:
        if "error" in o:
            continue
        name = o["path"].split("/repo/runs/")[1].replace("/gepa_state.bin", "")
        run = o["path"].split("/")[0][:8]
        bench = labels.get(name) or next((b for k, b in BENCH.items() if k in name), None)
        if name.startswith("loop/"):
            ds = name.split("/")[1]
            bench, model, provider = BENCH.get(ds), "glm-5.3-flash", "wafer/us"
        else:
            m = meta.get(name, {})
            model, provider = m.get("w"), m.get("p")
        yield {"name": name, "run": run, "bench": bench, "model": model, "provider": provider, **o}


def n_train(r) -> int:
    return 1 + max((i for t in r["trace"] or [] for i in (t[1] or [])), default=-1)


def keep(r, ds) -> bool:
    return (
        r["bench"] == BENCH[ds]
        and r["model"] == "glm-5.3-flash"
        and "agent" not in r["name"]
        and r["n_val"] == 300
        and r.get("ids_are_range", True)
    )


def val_obs(r):
    for row in r["subs"]:
        for k, v in enumerate(row):
            if v is not None:
                yield k, float(v)


def train_obs(r):
    for t in r["trace"] or []:
        if t[2] is None:
            continue
        new = t[3] if t[3] is not None else [None] * len(t[1])
        for i, o, nw in zip(t[1], t[2], new, strict=False):
            yield i, float(o)
            if nw is not None:
                yield i, float(nw)


def rates(obs, n):
    num, den = [0.0] * n, [0] * n
    for k, v in obs:
        if k < n:
            num[k] += v >= 1.0
            den[k] += 1
    return [num[k] / den[k] if den[k] else math.nan for k in range(n)]


def corr(a, b):
    pairs = [(x, y) for x, y in zip(a, b, strict=True) if not (math.isnan(x) or math.isnan(y))]
    if len(pairs) < 3:
        return math.nan, len(pairs)
    mx = sum(x for x, _ in pairs) / len(pairs)
    my = sum(y for _, y in pairs) / len(pairs)
    sxy = sum((x - mx) * (y - my) for x, y in pairs)
    sx = math.sqrt(sum((x - mx) ** 2 for x, _ in pairs))
    sy = math.sqrt(sum((y - my) ** 2 for _, y in pairs))
    return (sxy / (sx * sy) if sx and sy else math.nan), len(pairs)


def main():
    OUT.mkdir(exist_ok=True)
    all_runs = list(runs())
    report = {}
    for ds in BENCH:
        kept = [r for r in all_runs if keep(r, ds)]
        g3_plain = f"loop/{ds}/plain/gepa"
        train_ok = [r for r in kept if 140 <= n_train(r) <= 150]
        base = next(r for r in kept if r["name"] == g3_plain)
        others = [r for r in kept if r["name"] != g3_plain]
        cv = corr(rates(val_obs(base), 300), rates((x for r in others for x in val_obs(r)), 300))
        ct = corr(
            rates(train_obs(base), 150),
            rates((x for r in train_ok if r["name"] != g3_plain for x in train_obs(r)), 150),
        )
        p1, p2 = TaskMap(), TaskMap()
        for r in train_ok:
            tag = f"{r['run']}:{r['name']}"
            obs = list(train_obs(r))
            for k, v in obs:
                p2.observe("train", k, v, run=tag)
                if r["name"] != g3_plain:
                    p1.observe("train", k, v, run=tag)
        for r in kept:
            for k, v in val_obs(r):
                p2.observe("val", k, v, run=f"{r['run']}:{r['name']}")
        p1.save(OUT / f"taskmap_{ds}_p1.json")
        p2.save(OUT / f"taskmap_{ds}_p2.json")

        def classes(m, role, n):
            c = {"dead": 0, "settled": 0, "contested": 0, "unknown": 0}
            for k in range(n):
                c[m.item_class(role, k)] += 1
            return c

        def hard(m, n):
            return sum(
                1 for k in range(n) if (s := m.stats.get("train", {}).get(k)) and s.n >= 6 and 0.05 < s.rate <= 0.5
            )

        report[ds] = {
            "val_runs": [f"{r['run']}:{r['name']} ({r['provider']})" for r in kept],
            "train_runs": [f"{r['run']}:{r['name']}" for r in train_ok],
            "alignment_val_corr_g3plain_vs_rest": [round(cv[0], 3), cv[1]],
            "alignment_train_corr_g3plain_vs_rest": [round(ct[0], 3), ct[1]],
            "p1_train_classes": classes(p1, "train", 150),
            "p1_train_hard_rows": hard(p1, 150),
            "p2_val_classes": classes(p2, "val", 300),
            "p2_train_classes": classes(p2, "train", 150),
        }
    (OUT / "taskmaps_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
