"""GLITCHMAP identity, sibling of TRIBES: black, white, blood red, Bahnschrift, hard 45-degree cuts, plus one
horizontal 'glitch' slice through the wordmark. Usage: python brand.py OUT_DIR"""

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
FONT = "C:/Windows/Fonts/bahnschrift.ttf"
THEMES = {"light": ("#FFFFFF", "#0A0A0B", "#A0000C"), "dark": ("#0A0A0B", "#F4F4F2", "#C4001A")}
S = 4  # supersampling


def lockup(bg: str, ink: str, red: str, w: int = 880, h: int = 220) -> Image.Image:
    W, H = w * S, h * S
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT, 128 * S)
    try:
        font.set_variation_by_name("Bold")
    except Exception:
        pass
    text = "GLITCHMAP"
    x0, y0 = 150 * S, 40 * S
    d.text((x0, y0), text, font=font, fill=ink)
    bbox = d.textbbox((x0, y0), text, font=font)
    # the glitch: a slice of the wordmark shifted right, in red
    top, bot = int(bbox[1] + 0.52 * (bbox[3] - bbox[1])), int(bbox[1] + 0.64 * (bbox[3] - bbox[1]))
    band = img.crop((bbox[0], top, bbox[2], bot))
    img.paste(bg, (bbox[0], top, bbox[2] + 30 * S, bot))
    red_band = Image.new("RGB", band.size, bg)
    gray = band.convert("L")
    bg_l = Image.new("RGB", (1, 1), bg).convert("L").getpixel((0, 0))
    mask = gray.point(lambda v: 255 if abs(v - bg_l) > 60 else 0)
    red_band.paste(red, (0, 0, band.size[0], band.size[1]), mask)
    img.paste(red_band, (bbox[0] + 22 * S, top))
    # the mark: a square with the TRIBES cut (top-right, bottom-left), a red bar across it
    m = 96 * S
    mx, my = 28 * S, (H - m) // 2
    c = 26 * S
    d.polygon([(mx, my), (mx + m - c, my), (mx + m, my + c), (mx + m, my + m), (mx + c, my + m), (mx, my + m - c)],
              fill=ink)
    d.rectangle((mx - 6 * S, my + int(0.52 * m), mx + m + 14 * S, my + int(0.66 * m)), fill=red)
    return img.resize((w, h), Image.LANCZOS)


for name, (bg, ink, red) in THEMES.items():
    lockup(bg, ink, red).save(OUT / f"lockup-{name}.png")
print("ok")
