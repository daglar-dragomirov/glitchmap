"""Shared loaders for the 2026-12-04 replays (stdlib + numpy). No model call anywhere."""
from __future__ import annotations

import gzip
import json
import random
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent.parent
REPO = H.parent.parent
sys.path.insert(0, str(REPO / "src"))


def g3g4():
    return json.load(gzip.open(H / "data" / "g3g4.json.gz", "rt"))


BENCH_BY_NAME = [
    ("hotpot", "hotpotqa"), ("hover", "hover"), ("ifbench", "ifbench"), ("aime", "aime"), ("toolhop", "toolhop"),
    ("fnxl", "fnxl"), ("pupa", "pupa"), ("bfcl", "bfcl"), ("tau2", "tau2"), ("livebench", "livebench"),
    ("lcb", "lcb"), ("gpqa", "gpqa"), ("bird", "bird"), ("natplan", "natplan"),
]


def server_states():
    """All GEPA states fetched from the research server: list of dicts with
    name, bench, S (cands x items float array, nan = unread), parents, disc, total, trace."""
    raw = json.load(gzip.open(H / "data" / "gepa_matrices.json.gz", "rt"))
    labels = {}
    p = H / "data" / "labels.json"
    if p.exists():
        labels = json.loads(p.read_text())
    out = []
    for o in raw:
        if "error" in o:
            continue
        name = o["path"].split("/repo/runs/")[1].replace("/gepa_state.bin", "")
        S = np.array([[np.nan if x is None else x for x in r] for r in o["subs"]], dtype=float)
        bench = labels.get(name)
        if bench is None:
            for k, b in BENCH_BY_NAME:
                if k in name:
                    bench = b
                    break
        out.append({"name": name, "run": o["path"].split("/")[0][:8], "bench": bench, "S": S, "parents": o["parents"],
                    "disc": o["disc"], "total": o["total_evals"], "trace": o["trace"], "n_val": o["n_val"],
                    "mtime": o.get("mtime")})
    return out


def local_whole_runs():
    """The 20 complete whole runs of the rethink data (GLM stand, Luna stand, replica)."""
    sys.path.insert(0, str(REPO / "docs" / "rethink-replays"))
    import common

    out = []
    for stand, ds, arm, st in common.whole_runs():
        if not common.complete(stand, arm):
            continue
        subs = st["prog_candidate_val_subscores"]
        ids = sorted({int(k) for s in subs for k in s})
        idx = {k: i for i, k in enumerate(ids)}
        S = np.full((len(subs), len(ids)), np.nan)
        for c, s in enumerate(subs):
            for k, v in s.items():
                S[c, idx[int(k)]] = float(v)
        par = [(p[0] if p else None) for p in st["parent_program_for_candidate"]]
        tr = []
        for e in st.get("full_program_trace") or []:
            tr.append([e.get("selected_program_candidate"), e.get("subsample_ids"), e.get("subsample_scores"),
                       e.get("new_subsample_scores"), e.get("new_program_idx", -1)])
        out.append({"name": f"{stand}/{ds}/{arm}", "bench": {"hotpot": "hotpotqa"}.get(ds, ds), "S": S, "parents": par,
                    "disc": st.get("num_metric_calls_by_discovery"), "total": st.get("total_num_evals"), "trace": tr,
                    "n_val": len(ids), "stand": stand})
    return out


def boot_ci(vals, n=4000, seed=0):
    vals = np.asarray(list(vals), dtype=float)
    if len(vals) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    bs = vals[rng.integers(0, len(vals), size=(n, len(vals)))].mean(axis=1)
    return float(vals.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def fmt(t, scale=100.0, nd=2):
    return f"{scale * t[0]:+.{nd}f} [{scale * t[1]:+.{nd}f}, {scale * t[2]:+.{nd}f}]"


def cluster_boot(groups, stat, n=2000, seed=0):
    """groups: list of per-cluster payloads; stat(list_of_payloads) -> float. Bootstrap over clusters."""
    rng = random.Random(seed)
    base = stat(groups)
    bs = sorted(stat([groups[rng.randrange(len(groups))] for _ in groups]) for _ in range(n))
    return base, bs[int(0.025 * n)], bs[int(0.975 * n) - 1]
