# Generates the GLITCHMAP identity (needs shapely, pillow; font: Windows Bahnschrift).
"""GLITCHMAP identity, sibling of MORPHEN: black, white, blood red; hard 45-degree cuts; the same letter system, plus one
horizontal glitch slice through the wordmark, shifted and red. The mark: MORPHEN's cut frame around a 3x3 map, one
cell red and knocked out of the grid (a located failure). Geometry -> SVG + supersampled PNG.
Usage: python brand.py OUT_DIR"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from shapely import affinity
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

INK = "#0A0A0B"     # black
COAL = "#141416"
GRAPH = "#232327"
ASH = "#8C8C92"
WHITE = "#F4F4F2"
RED = "#A0000C"     # blood red on white
RED_D = "#C4001A"   # the same red, lifted to stay blood-red on black
FONT = "C:/Windows/Fonts/bahnschrift.ttf"

CUT, R = 14, 0        # the one cut: top-right and bottom-left, 45 degrees; every other corner square


def chamfer(g, r=R):
    if not r:
        return g
    return g.buffer(-r, join_style="mitre", mitre_limit=10).buffer(r, join_style="bevel")


def cut_corners(g, c=CUT):
    x0, y0, x1, y1 = g.bounds
    tr = Polygon([(x1 - c, y0 - 1), (x1 + 1, y0 - 1), (x1 + 1, y0 + c)])
    bl = Polygon([(x0 - 1, y1 - c), (x0 - 1, y1 + 1), (x0 + c, y1 + 1)])
    return g.difference(tr).difference(bl)


def U(*gs):
    return unary_union(gs)


# ---------- letters: cap height 100, stroke 20 ----------
def T():
    return U(box(0, 0, 72, 20), box(26, 0, 46, 100))


def Rr():
    bowl = box(0, 0, 72, 60).difference(box(20, 20, 52, 40))
    leg = Polygon([(30, 50), (52, 50), (72, 100), (50, 100)])
    return U(bowl, box(0, 0, 20, 100), leg)


def I():
    return box(0, 0, 20, 100)


def B():
    outer = U(box(0, 0, 66, 60), box(0, 40, 72, 100))
    return outer.difference(box(20, 20, 46, 40)).difference(box(20, 60, 52, 80))


def E():
    return U(box(0, 0, 20, 100), box(0, 0, 72, 20), box(0, 40, 60, 60), box(0, 80, 72, 100))


def S():
    return U(box(0, 0, 72, 20), box(0, 0, 20, 60), box(0, 40, 72, 60), box(52, 40, 72, 100), box(0, 80, 72, 100),
             box(52, 0, 72, 32), box(0, 68, 20, 100))


def M():
    return U(box(0, 0, 92, 20), box(0, 0, 20, 100), box(36, 0, 56, 72), box(72, 0, 92, 100))


def O():  # noqa: E743
    return box(0, 0, 72, 100).difference(box(20, 20, 52, 80))


def P():
    return U(box(0, 0, 72, 60).difference(box(20, 20, 52, 40)), box(0, 0, 20, 100))


def H():
    return U(box(0, 0, 20, 100), box(52, 0, 72, 100), box(0, 40, 72, 60))


def N():
    return U(box(0, 0, 20, 100), box(52, 0, 72, 100), Polygon([(0, 0), (22, 0), (72, 100), (50, 100)]))


def G():
    return U(box(0, 0, 72, 20), box(0, 0, 20, 100), box(0, 80, 72, 100), box(52, 40, 72, 100), box(36, 40, 72, 60))


def L():
    return U(box(0, 0, 20, 100), box(0, 80, 66, 100))


def C():
    return U(box(0, 0, 72, 20), box(0, 0, 20, 100), box(0, 80, 72, 100))


def A():
    return U(box(0, 0, 72, 20), box(0, 0, 20, 100), box(52, 0, 72, 100), box(0, 40, 72, 60))


def wordmark(gap=16):
    parts, x = [], 0
    for f in (G, L, I, T, C, H, M, A, P):
        g = chamfer(cut_corners(f()))
        parts.append(affinity.translate(g, x, 0))
        x += g.bounds[2] - g.bounds[0] + gap
    return unary_union(parts)


# ---------- the mark: three forms, one chosen (red), on one base, in a cut frame ----------
def mark():
    """MORPHEN's frame (big cuts top-right and bottom-left, HUD gaps left and right). Inside, a 3x3 map of cells; one
    cell is not there: it sits displaced up and right of its slot, in red (the failure, found and located)."""
    big, small = 24, 8
    outer = Polygon([(small, 0), (100 - big, 0), (100, big), (100, 100 - small), (100 - small, 100), (big, 100),
                     (0, 100 - big), (0, small)])
    ring = outer.difference(outer.buffer(-7, join_style="mitre"))
    ring = ring.difference(box(-1, 44, 8, 56)).difference(box(92, 44, 101, 56))   # HUD gaps
    cell, gap, x0, y0 = 16, 5, 21.5, 21.5
    cells = []
    for r in range(3):
        for c in range(3):
            if (r, c) == (1, 2):
                continue
            g = box(x0 + c * (cell + gap), y0 + r * (cell + gap), x0 + c * (cell + gap) + cell, y0 + r * (cell + gap) + cell)
            cells.append(g)
    # the empty slot keeps a thin outline, the missing cell sits displaced and cut
    sx, sy = x0 + 2 * (cell + gap), y0 + (cell + gap)
    slot = box(sx, sy, sx + cell, sy + cell).difference(box(sx + 2.5, sy + 2.5, sx + cell - 2.5, sy + cell - 2.5))
    dx, cc = 8, 5  # displaced right, towards the frame's HUD gap; the MORPHEN cut on its corners
    red = Polygon([(sx + dx, sy), (sx + dx + cell - cc, sy), (sx + dx + cell, sy + cc), (sx + dx + cell, sy + cell),
                   (sx + dx + cc, sy + cell), (sx + dx, sy + cell - cc)])
    return unary_union([ring, *cells, slot]), red


def lean(g, deg=14):
    """The whole mark leans forward; refit into the 100-unit box (width 125 -> 100, centred vertically)."""
    g = affinity.skew(g, xs=-deg, origin=(50, 50))
    g = affinity.translate(g, 12.47, 0)
    g = affinity.scale(g, 0.8, 0.8, origin=(0, 0))
    return affinity.translate(g, 0, 10)


# ---------- output ----------
def polys(g):
    return list(g.geoms) if isinstance(g, MultiPolygon) else [g]


def svg_path(g, dx=0, dy=0, s=1.0):
    d = []
    for p in polys(g):
        for ring in [p.exterior, *p.interiors]:
            pts = list(ring.coords)[:-1]
            d.append("M" + " L".join(f"{(x + dx) * s:.2f} {(y + dy) * s:.2f}" for x, y in pts) + " Z")
    return " ".join(d)


def draw_geom(img, g, color, dx, dy, s):
    m = Image.new("L", img.size, 0)
    dr = ImageDraw.Draw(m)
    for p in polys(g):
        dr.polygon([((x + dx) * s, (y + dy) * s) for x, y in p.exterior.coords], fill=255)
        for hole in p.interiors:
            dr.polygon([((x + dx) * s, (y + dy) * s) for x, y in hole.coords], fill=0)
    img.paste(Image.new("RGBA", img.size, color), (0, 0), m)


def render(layers, w, h, s, bg=(0, 0, 0, 0), ss=4):
    """layers: (geom, color, dx, dy) in units; s = px per unit at final size."""
    img = Image.new("RGBA", (w * ss, h * ss), bg)
    for g, c, dx, dy in layers:
        draw_geom(img, g, c, dx, dy, s * ss)
    return img.resize((w, h), Image.LANCZOS)


def write_svg(path, layers, vw, vh, bg=None):
    body = "".join(f'<path fill="{c}" fill-rule="evenodd" d="{svg_path(g, dx, dy)}"/>' for g, c, dx, dy in layers)
    rect = f'<rect width="{vw}" height="{vh}" fill="{bg}"/>' if bg else ""
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {vw} {vh}">{rect}{body}</svg>\n')


def font(size, weight="Bold"):
    f = ImageFont.truetype(FONT, size)
    try:
        f.set_variation_by_name(weight)
    except Exception:
        pass
    return f


MONO, REDP = mark()
WORD_FULL = wordmark()
BAND = box(-40, 40, WORD_FULL.bounds[2] + 40, 60)  # the glitch slice: exactly the crossbar band of G, H, A, P
SHIFT = 11
WORD = WORD_FULL.difference(BAND)                                  # the ink wordmark with the slice taken out
GLITCH = affinity.translate(WORD_FULL.intersection(BAND), SHIFT, 0)  # the slice, displaced, in red
WW = WORD_FULL.bounds[2] + SHIFT


def mark_layers(mono, red, dx=0, dy=0):
    return [(MONO, mono, dx, dy), (REDP, red, dx, dy)]


# mark: transparent, light and dark
for name, mono, red in (("light", INK, RED), ("dark", WHITE, RED_D)):
    suffix = "" if name == "light" else "-dark"
    render(mark_layers(mono, red, 4, 4), 512, 512, 512 / 108).save(OUT / f"mark{suffix}-512.png")
    write_svg(OUT / f"glitchmap-mark{suffix}.svg", mark_layers(mono, red), 100, 100)

# tile icons (black tile, white + red): favicon, apple touch, header
tile = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)])
for px, fname in ((32, "favicon-32.png"), (180, "apple-touch-icon.png"), (512, "icon-512.png")):
    pad = 10 if px >= 64 else 4
    u = 100 + 2 * pad
    render([(affinity.scale(tile, u / 100, u / 100, origin=(0, 0)), INK, 0, 0)] + mark_layers(WHITE, RED_D, pad, pad),
           px, px, px / u).save(OUT / fname)
render(mark_layers(WHITE, RED_D, 2, 2), 208, 208, 208 / 104).save(OUT / "logo-header.png")
write_svg(OUT / "glitchmap-mark-small.svg", [(tile, INK, 0, 0)] + mark_layers(WHITE, RED_D), 100, 100)

# lockup: mark (110 units tall) + wordmark (cap 62 units), red rule under the word
WS = 0.62
word = affinity.scale(WORD, WS, WS, origin=(0, 0))
rule = Polygon([(0, 0), (WW * WS * 0.30 - 4, 0), (WW * WS * 0.30, 4), (0, 4)])
LW, LH = 110 + 26 + WW * WS + 6, 106


glitch = affinity.scale(GLITCH, WS, WS, origin=(0, 0))


def lockup_layers(mono, red):
    return (mark_layers(mono, red, 3, 3) + [(word, mono, 139, 3 + (110 - 62) / 2 - 4)]
            + [(glitch, red, 139, 3 + (110 - 62) / 2 - 4)]
            + [(rule, red, 139, 3 + (110 - 62) / 2 + 62 + 6)])


for name, mono, red in (("light", INK, RED), ("dark", WHITE, RED_D)):
    s = 8
    render(lockup_layers(mono, red), int(LW * s), int(LH * s), s).save(OUT / f"lockup-{name}.png")
    write_svg(OUT / f"glitchmap-lockup-{name}.svg", lockup_layers(mono, red), round(LW, 1), LH)

# social preview 1280 x 640
W, H = 1280, 640
img = Image.new("RGBA", (W, H), INK)
d = ImageDraw.Draw(img)
for x in range(0, W, 40):
    d.line([(x, 0), (x, H)], fill=COAL)
for y in range(0, H, 40):
    d.line([(0, y), (W, y)], fill=COAL)
d.polygon([(W - 150, 0), (W - 70, 0), (W - 390, H), (W - 470, H)], fill="#1B0003")
d.polygon([(W - 56, 0), (W - 40, 0), (W - 360, H), (W - 376, H)], fill=RED_D)
for (x, y, sx, sy) in ((40, 40, 1, 1), (W - 40, 40, -1, 1), (40, H - 40, 1, -1), (W - 40, H - 40, -1, -1)):
    d.line([(x, y), (x + 46 * sx, y)], fill=ASH, width=3)
    d.line([(x, y), (x, y + 46 * sy)], fill=ASH, width=3)
LS = min(1.85, (W - 96 - 440) / LW)  # long words scale down to stay clear of the diagonal
lk = render(lockup_layers(WHITE, RED_D), int(LW * LS), int(LH * LS), LS)
img.alpha_composite(lk, (96, 104))
d.text((100, 104 + lk.size[1] + 22), "CERTIFIED FAILURE TAXONOMIES", font=font(30, "SemiBold"), fill=WHITE)
d.text((100, 104 + lk.size[1] + 62), "FOR GEPA  ·  DSPY  ·  CLAUDE CODE AGENTS", font=font(22, "SemiBold"), fill=ASH)
stats = (("κ + LIFT", "CERTIFIED MODES"), ("7×", "CHEAPER JUDGE"), ("1 HOOK", "INTO GEPA"))
for i, (big, small) in enumerate(stats):
    x, y = 100 + 262 * i, min(450, 104 + lk.size[1] + 150)
    d.polygon([(x, y), (x + 6, y), (x + 6, y + 96), (x, y + 96)], fill=RED_D)
    d.text((x + 24, y - 6), big, font=font(52), fill=WHITE)
    d.text((x + 24, y + 72), small, font=font(17, "SemiBold"), fill=ASH)
d.text((W - 100, H - 62), "LIBRARY  ·  CLI  ·  CLAUDE CODE PLUGIN", font=font(24, "SemiBold"), fill=WHITE, anchor="rs")
img.convert("RGB").save(OUT / "social-preview.png", optimize=True)
print("ok", sorted(p.name for p in OUT.iterdir()))
