"""Smoke-test chart in the TRIBES style: grey bars for the baselines, red for the GLITCHMAP-targeted child, gain in
percentage points at the end of the red bar. Usage: python charts.py SUMMARY_JSON OUT_DIR"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager, patheffects  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
font_manager.fontManager.addfont("C:/Windows/Fonts/bahnschrift.ttf")
plt.rcParams["font.family"] = "Bahnschrift"
THEMES = {
    "light": dict(bg="#FFFFFF", ink="#0A0A0B", muted="#5C5C62", grid="#E9E9EB", red="#A0000C", grey="#B9B9BE",
                  grey2="#D9D9DC"),
    "dark": dict(bg="#0A0A0B", ink="#F4F4F2", muted="#A0A0A6", grid="#1E1E22", red="#C4001A", grey="#4A4A50",
                 grey2="#2E2E33"),
}


def heavy(c, w=0.6):
    return [patheffects.withStroke(linewidth=w, foreground=c)]


def bar(ax, y, v, color, h, k):
    dy = 0.62 * h
    dx = min(dy * k, max(v - 0.5, 0))
    pts = [(0, y - h / 2), (v, y - h / 2), (v, y + h / 2 - dy), (v - dx, y + h / 2), (0, y + h / 2)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="none", zorder=3))


s = json.loads(SRC.read_text(encoding="utf-8"))
rows = [("DEV PASS RATE", s["dev_pass_rate"]), ("DEV MEAN SCORE", s["dev_mean_score"])]
for name, t in THEMES.items():
    fig, ax = plt.subplots(figsize=(8.6, 3.6), dpi=200)
    fig.patch.set_facecolor(t["bg"])
    ax.set_facecolor(t["bg"])
    fig.subplots_adjust(left=0.2, right=0.985, top=0.72, bottom=0.08)
    pos = ax.get_position()
    k = (118 / (pos.width * 8.6)) / (2.4 / (pos.height * 3.6))
    h = 0.24
    for i, (lab, d) in enumerate(rows):
        yc = 1 - i
        vals = [("parent", 100 * d["parent"], t["grey2"]), ("plain", 100 * d["plain"], t["grey"]),
                ("glitchmap", 100 * d["glitchmap"], t["red"])]
        for j, (arm, v, col) in enumerate(vals):
            y = yc + h * (1 - j) * 1.08
            bar(ax, y, v, col, h, k)
            ax.text(v + 0.9, y, f"{v:.1f}", va="center", fontsize=9.5, color=t["ink"] if arm == "glitchmap" else t["muted"])
        g = 100 * (d["glitchmap"] - d["parent"])
        ax.text(100 * d["glitchmap"] + 7, yc - h * 1.08, f"{g:+.1f} pp", va="center", fontsize=12.5, color=t["red"],
                path_effects=heavy(t["red"], 0.5))
    ax.set_xlim(0, 118)
    ax.set_ylim(-0.6, 1.6)
    ax.set_yticks([1, 0], [r[0] for r in rows])
    for lbl in ax.get_yticklabels():
        lbl.set_color(t["ink"])
        lbl.set_fontsize(11)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.set_xticks(range(0, 101, 20))
    ax.tick_params(axis="x", colors=t["muted"], labelsize=9, length=0)
    ax.grid(axis="x", color=t["grid"], lw=0.8, zorder=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.axvline(0, color=t["ink"], lw=1.2, zorder=4)
    n = s["n_items"]["dev"]
    fig.text(0.015, 0.95, "SMOKE TEST — CONSTRAINED WRITING, GLM 5.3 FLASH", fontsize=14, color=t["ink"], va="top",
             path_effects=heavy(t["ink"]))
    fig.text(0.015, 0.865, f"one mutation of the pipeline instruction; {n} DEV items x {s['samples']} samples; "
                           f"red number = gain over the parent", fontsize=9.5, color=t["muted"], va="top")
    x0 = 0.015
    for col, txt in ((t["grey2"], "parent"), (t["grey"], "plain reflection"), (t["red"], "reflection + GLITCHMAP plan")):
        fig.add_artist(Polygon([(x0, 0.77), (x0 + 0.022, 0.77), (x0 + 0.022, 0.79), (x0 + 0.017, 0.80), (x0, 0.80)],
                               closed=True, transform=fig.transFigure, facecolor=col, edgecolor="none"))
        fig.text(x0 + 0.03, 0.785, txt, fontsize=9.5, color=t["ink"], va="center")
        x0 += 0.03 + 0.0105 * len(txt) + 0.04
    fig.savefig(OUT / f"chart-smoke-{name}.png", facecolor=t["bg"])
    plt.close(fig)
print("ok")
