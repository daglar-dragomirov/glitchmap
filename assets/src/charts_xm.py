"""GEPA vs GEPA + AdaMAST vs GEPA + GLITCHMAP, DEV300 per benchmark, in the TRIBES style.
Usage: python charts_xm.py results/xm-20261130/report.json OUT_DIR"""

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
    "light": dict(bg="#FFFFFF", ink="#0A0A0B", muted="#5C5C62", grid="#E9E9EB", red="#A0000C", g1="#D9D9DC",
                  g2="#9A9AA0"),
    "dark": dict(bg="#0A0A0B", ink="#F4F4F2", muted="#A0A0A6", grid="#1E1E22", red="#C4001A", g1="#2E2E33",
                 g2="#5E5E66"),
}
NAMES = {"hotpot": "HOTPOTQA", "ifbench": "IFBENCH", "hover": "HOVER"}
rep = json.loads(SRC.read_text(encoding="utf-8"))


def heavy(c, w=0.6):
    return [patheffects.withStroke(linewidth=w, foreground=c)]


def bar(ax, y, v, color, h, k, x0=40):
    dy = 0.62 * h
    dx = min(dy * k, max(v - x0 - 0.5, 0))
    pts = [(x0, y - h / 2), (v, y - h / 2), (v, y + h / 2 - dy), (v - dx, y + h / 2), (x0, y + h / 2)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="none", zorder=3))


rows = [(ds, rep["datasets"][ds]) for ds in ("hotpot", "ifbench", "hover") if ds in rep["datasets"]]
for name, t in THEMES.items():
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=200)
    fig.patch.set_facecolor(t["bg"])
    ax.set_facecolor(t["bg"])
    fig.subplots_adjust(left=0.16, right=0.985, top=0.76, bottom=0.08)
    pos = ax.get_position()
    k = (75 / (pos.width * 8.6)) / ((len(rows) + 0.4) / (pos.height * 4.6))
    h = 0.24
    for i, (ds, d) in enumerate(rows):
        yc = len(rows) - 1 - i
        m = d["mean"]
        for j, (arm, col) in enumerate((("gepa", t["g1"]), ("adamast", t["g2"]), ("glitchmap", t["red"]))):
            y = yc + h * (1 - j) * 1.08
            v = 100 * m[arm]
            bar(ax, y, v, col, h, k)
            ax.text(v + 0.5, y, f"{v:.1f}", va="center", fontsize=9.5,
                    color=t["ink"] if arm == "glitchmap" else t["muted"])
            if arm != "gepa":
                p = d["paired"][f"{arm}-gepa"]
                sig = p["ci_pp"][0] > 0 or p["ci_pp"][1] < 0
                c = (t["red"] if arm == "glitchmap" else t["ink"]) if sig else t["muted"]
                ax.text(v + 4.8, y, f"{p['diff_pp']:+.1f} pp [{p['ci_pp'][0]:+.1f}, {p['ci_pp'][1]:+.1f}]",
                        va="center", fontsize=9.5, color=c, path_effects=heavy(c, 0.3))
    ax.set_xlim(40, 115)
    ax.set_ylim(-0.6, len(rows) - 0.4 + 0.2)
    ax.set_yticks(range(len(rows) - 1, -1, -1), [NAMES[ds] for ds, _ in rows])
    for lbl in ax.get_yticklabels():
        lbl.set_color(t["ink"])
        lbl.set_fontsize(11)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.set_xticks(range(40, 101, 10))
    ax.tick_params(axis="x", colors=t["muted"], labelsize=9, length=0)
    ax.grid(axis="x", color=t["grid"], lw=0.8, zorder=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.text(0.015, 0.95, "GEPA vs + AdaMAST vs + GLITCHMAP — DEV300, GLM 5.3 FLASH", fontsize=14, color=t["ink"],
             va="top", path_effects=heavy(t["ink"]))
    fig.text(0.015, 0.885, "accuracy, %; paired difference vs GEPA with 95 % CI; one seed; equal metric-call budgets",
             fontsize=9.5, color=t["muted"], va="top")
    x0 = 0.015
    for col, txt in ((t["g1"], "GEPA (RIDER-4D program)"), (t["g2"], "+ AdaMAST"), (t["red"], "+ GLITCHMAP")):
        fig.add_artist(Polygon([(x0, 0.81), (x0 + 0.022, 0.81), (x0 + 0.022, 0.828), (x0 + 0.017, 0.838), (x0, 0.838)],
                               closed=True, transform=fig.transFigure, facecolor=col, edgecolor="none"))
        fig.text(x0 + 0.03, 0.824, txt, fontsize=9.5, color=t["ink"], va="center")
        x0 += 0.03 + 0.0105 * len(txt) + 0.04
    fig.savefig(OUT / f"chart-xm-{name}.png", facecolor=t["bg"])
    plt.close(fig)
print("ok")
