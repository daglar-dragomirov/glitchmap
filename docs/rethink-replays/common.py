"""Shared helpers for the rethink replays (stdlib only).

Data: docs/rethink-replays/data, fetched read-only from the research server on 2026-12-03: PS0-PS5 screen outputs,
whole-run GEPA states as JSON views (GLM stand 2026-11-30, Luna stand 2026-12-02), the exact-replication runs.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def mean(v):
    v = list(v)
    return sum(v) / len(v) if v else float("nan")


def sd(v):
    v = list(v)
    if len(v) < 2:
        return float("nan")
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def corr(a, b):
    a, b = list(a), list(b)
    if len(a) < 3:
        return float("nan")
    ma, mb = mean(a), mean(b)
    sa = math.sqrt(sum((x - ma) ** 2 for x in a))
    sb = math.sqrt(sum((y - mb) ** 2 for y in b))
    if sa == 0 or sb == 0:
        return float("nan")
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb)


def boot_ci(vals, n=4000, seed=0, stat=mean):
    vals = list(vals)
    if not vals:
        return (float("nan"), float("nan"), float("nan"))
    rng = random.Random(seed)
    bs = sorted(stat([vals[rng.randrange(len(vals))] for _ in vals]) for _ in range(n))
    return stat(vals), bs[int(0.025 * n)], bs[int(0.975 * n) - 1]


def fmt_ci(t, scale=100.0, nd=2):
    return f"{scale * t[0]:+.{nd}f} [{scale * t[1]:+.{nd}f}, {scale * t[2]:+.{nd}f}]"


def whole_runs():
    """Every whole GEPA run with a saved state: (stand, ds, arm, state dict)."""
    out = []
    for stand in ("glm", "luna"):
        for d in sorted((DATA / stand / "runs").glob("*/*")):
            p = d / "gepa" / "state.json"
            if p.exists():
                st = load(p)
                if "full_program_trace" in st:
                    out.append((stand, d.parent.name, d.name.replace("-s0", ""), st))
    for d in sorted((DATA / "replica").glob("ifbench-*-seed*")):
        p = d / "state.json"
        if p.exists():
            st = load(p)
            if isinstance(st.get("full_program_trace"), list):
                arm = "gepa" if "baseline" in d.name else "adamast"
                out.append(("replica", "ifbench", f"{arm}-{d.name.split('-')[-1]}", st))
    return out


def complete(stand, arm):
    """The replication's seeds 2-3 were killed early: keep only complete runs."""
    return not (stand == "replica" and not arm.endswith("seed1"))


def val_vec(st, idx):
    d = st["prog_candidate_val_subscores"][idx]
    return {int(k): float(v) for k, v in d.items()}


def ps_nodes():
    """(node, ds, mutations, scores, cfg) for every proposal screen."""
    out = []
    for node in ("PS0", "PS1", "PS2", "PS3", "PS4", "PS5"):
        cfg = load(DATA / "ps" / node / "experiments" / "screens" / "node.json")
        for d in sorted((DATA / "ps" / node / "runs" / "ps").glob("*")):
            out.append((node, d.name, load(d / "mutations.json"), load(d / "scores.json"), cfg))
    return out
