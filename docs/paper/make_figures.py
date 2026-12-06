"""Figure 1 of the paper: where the gain sits, split by the seed's per-item pass rate (never / flaky / always).

Bars are contributions to the net gain in percentage points: row share x (best - seed) within each bin, so the three
segments sum to the net gain (black tick). Negative contributions (regressions) extend left of zero.
GEPA rows: S1's saved reads with split-half bins (docs/round-r-data/s1_split_half.py): the bin comes from three seed
reads and the seed's mean from the other three, so regression to the mean does not move gain between bins.
MORPHEN row: D3.2 (docs/round-r-data/d32_morphen_anatomy.py), whose bins come from reads separate from the scores.

    uv run --no-project --with matplotlib python docs/paper/make_figures.py [path to rider-4d]
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "round-r-data"
sys.path.insert(0, str(DATA))
import d32_morphen_anatomy as d32  # noqa: E402
import s1_split_half as sh  # noqa: E402

TASKS = ["aime", "bfcl", "bird", "gpqa", "lcb", "livebench", "natplan", "toolhop"]
NAMES = {"aime": "AIME", "bfcl": "BFCL", "bird": "BIRD", "gpqa": "GPQA", "lcb": "LiveCodeBench",
         "livebench": "LiveBench", "natplan": "NATURAL PLAN", "toolhop": "ToolHop"}  # fmt: skip
BINS = ("never", "flaky", "always")
COLORS = {"never": "#257de0", "flaky": "#f47230", "always": "#00b894"}  # validated: dataviz validate_palette.js
LABELS = {"never": "seed never solves", "flaky": "seed solves sometimes", "always": "seed always solves"}


def s1_rows():
    items = sh.load()
    rows = []
    for t in TASKS:
        c = {b: 100 * v for b, v in sh.contrib([i for i in items if i[0] == t]).items()}
        rows.append((NAMES[t], c, sum(c.values())))
    pooled = {b: 100 * v for b, v in sh.contrib(items).items()}
    return rows, ("GEPA, pooled", pooled, sum(pooled.values()))


def morphen_row():
    bins = d32.seed_bins()
    tot, c = 0, dict.fromkeys(BINS, 0.0)
    with gzip.open(d32.ROWS, "rt", encoding="utf-8") as fh:
        for x in fh:
            r = json.loads(x)
            if r["role"] != "PARETO" or r["ds"] not in TASKS or r["opt"] not in ("gepa", "mipro", "simba"):
                continue
            if r["uid"] not in bins:
                continue
            keys, scores = d32.lit(r["keys"]), d32.lit(r["scores"])
            f = d32.pick(keys)
            s = {k: (0.0 if scores.get(k) is None else float(scores[k])) for k in d32.FORMS}
            c[bins[r["uid"]]] += (s[f] >= 1) - (s["rigid"] >= 1)
            tot += 1
    c = {b: 100 * v / tot for b, v in c.items()}
    return ("Vote over agent forms, pooled", c, sum(c.values()))


def codes_figure():
    """Figure: every code of every judge arm, fire rate on passing runs (x) against failed runs (y), read 1."""
    import zero_cost_checks as zc

    pts = zc.code_points()
    blind = {"A0", "A1", "A2", "S"}
    fig, ax = plt.subplots(figsize=(3.3, 3.0))
    ax.axvspan(0, 0.05, color="#eeeeee", zorder=0)
    ax.plot([0, 1], [0, 1], color="#999999", linewidth=0.7, linestyle="--", zorder=1)
    for grp, color, label in ((blind, "#257de0", "score-blind judge (taxonomy as used)"),
                              ({"B", "C"}, "#f47230", "score-aware judge (positive control)")):  # fmt: skip
        sel = [q for q in pts if q["arm"] in grp and q["fires"] >= 3]
        rest = [q for q in sel if not q["certified"]]
        ax.scatter([q["pass_rate"] for q in rest], [q["fail_rate"] for q in rest],
                   s=9, color=color, alpha=0.55, linewidths=0, label=label, zorder=2)  # fmt: skip
        cert = [q for q in sel if q["certified"]]
        ax.scatter([q["pass_rate"] for q in cert], [q["fail_rate"] for q in cert], s=30, facecolor=color,
                   edgecolor="#191919", linewidths=0.9, zorder=3)  # fmt: skip
    ax.scatter([], [], s=30, facecolor="white", edgecolor="#191919", linewidths=0.9, label="certified")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("fires on passing runs", fontsize=6.5)
    ax.set_ylabel("fires on failed runs", fontsize=6.5)
    ax.tick_params(labelsize=6.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.text(0.055, 0.97, r"pass-fire $\leq$ 5 %", fontsize=5.5, color="#666666", va="top")
    ax.legend(fontsize=5.5, frameon=False, loc="lower right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig_codes.{ext}", dpi=200, bbox_inches="tight")
    n = {g: sum(1 for q in pts if (q["arm"] in blind) == g and q["fires"] >= 3) for g in (True, False)}
    c = {g: sum(1 for q in pts if (q["arm"] in blind) == g and q["certified"]) for g in (True, False)}
    print(f"codes plotted: score-blind {n[True]} (certified {c[True]}), score-aware {n[False]} (certified {c[False]})")


def main():
    codes_figure()
    rows, pooled = s1_rows()
    rows.sort(key=lambda r: r[2])
    allrows = [*rows, pooled, morphen_row()]
    fig, ax = plt.subplots(figsize=(3.4, 3.3))
    for y, (_name, c, net) in enumerate(allrows):
        pos, neg = 0.0, 0.0
        for b in BINS:
            v = c[b]
            left = pos if v >= 0 else neg
            ax.barh(y, v, left=left, height=0.66, color=COLORS[b], edgecolor="white", linewidth=1.0,
                    label=LABELS[b] if y == 0 else None)  # fmt: skip
            if v >= 0:
                pos += v
            else:
                neg += v
        ax.plot([net, net], [y - 0.38, y + 0.38], color="#191919", linewidth=1.6)
    ax.axhline(len(rows) - 0.5, color="#bbbbbb", linewidth=0.8)
    ax.axvline(0, color="#666666", linewidth=0.8)
    ax.set_yticks(range(len(allrows)), [r[0] for r in allrows], fontsize=6.5)
    ax.set_xlabel("contribution to the net gain (pp); black tick: net gain", fontsize=6.5)
    ax.tick_params(axis="x", labelsize=6.5)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(
        fontsize=6,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.35, 1.0),
        ncol=3,
        handlelength=1.2,
        columnspacing=0.8,
    )
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig_anatomy.{ext}", dpi=200, bbox_inches="tight")
    for name, c, net in allrows:
        print(f"{name:34s} net {net:+6.2f}  " + "  ".join(f"{b} {c[b]:+6.2f}" for b in BINS))


if __name__ == "__main__":
    main()
