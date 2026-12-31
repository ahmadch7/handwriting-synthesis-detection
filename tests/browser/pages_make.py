"""python tests/browser/pages_make.py OUT_DIR FONT_DIR [N] [SEED]   stand-in scans for lines_make.py where the CSAFE pages cannot be fetched

N pages of 2550 x 3300 pixels (300 dpi) in handwriting fonts (any .ttf or .woff2 below FONT_DIR), every word moved, turned, scaled and bent a little, with uneven ink, paper grain
and scanner noise. They are NOT handwriting: good enough to compare two versions of the line finder and to time them, not to say how well lines are found on real pages."""
import sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path[:0] = ["scripts"]
from v18_letters_make import TEXTS  # noqa: E402


def page(font, seed):
    r = np.random.default_rng(seed); size = int(r.uniform(70, 120)); f = ImageFont.truetype(str(font), size); lead = int(size * r.uniform(1.25, 1.9)); ink = np.zeros((3300, 2550), np.float32)
    x, y, left = r.uniform(180, 330), r.uniform(220, 500), None; left = x; slope = r.normal(0, .008)
    for w in (" ".join([TEXTS[seed % 2], TEXTS[1 - seed % 2]]) if r.random() < .5 else TEXTS[seed % 2]).split():
        wide = f.getlength(w) * 1.05
        if x + wide > 2550 - left * .7: x = left + r.normal(0, 14); y += lead
        if y > 3000: break
        im = Image.new("L", (int(wide) + 80, size * 3), 0); ImageDraw.Draw(im).text((40, size * .7), w, 255, font=f); a = np.array(im, np.float32) / 255; h, b = a.shape
        yy, xx = np.mgrid[0:h, 0:b].astype(np.float32); p = r.uniform(0, 6.28, 4); k = 6.28 / (size * r.uniform(1.5, 3, 4)); q = size * .02
        a = cv2.remap(a, (xx + q * np.sin(k[0] * yy + p[0]) + q * np.sin(k[1] * xx + p[1])).astype(np.float32), (yy + q * np.sin(k[2] * xx + p[2]) + q * np.sin(k[3] * yy + p[3])).astype(np.float32), cv2.INTER_LINEAR)
        a = cv2.warpAffine(a, cv2.getRotationMatrix2D((b / 2, h / 2), r.normal(0, 1.2), r.normal(1, .04)), (b, h)); X, Y = int(x), int(y + slope * (x - left) + r.normal(0, size * .04))
        s = ink[Y:Y + h, X:X + b]; np.maximum(s, a[:s.shape[0], :s.shape[1]] * r.uniform(.82, 1), out=s); x += wide + size * r.uniform(.2, .42)
    flow = cv2.resize(r.uniform(.72, 1, (3300 // 25, 2550 // 25)).astype(np.float32), (2550, 3300), interpolation=cv2.INTER_CUBIC); dark = r.uniform(30, 95)
    paper = r.uniform(236, 252) + cv2.resize(r.normal(0, 2, (66, 51)).astype(np.float32), (2550, 3300)); g = paper - (paper - dark) * cv2.GaussianBlur(ink * flow, (0, 0), 1.1)
    return np.clip(g + r.normal(0, r.uniform(.8, 2.2), g.shape), 0, 255).astype(np.uint8)


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); fonts = sorted(p for p in Path(sys.argv[2]).rglob("*") if p.suffix in (".ttf", ".woff2") and "/node_modules/" not in str(p) or p.name.endswith("-latin-400-normal.woff2")); n = int(sys.argv[3]) if len(sys.argv) > 3 else 28; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    for i in range(n): cv2.imwrite(str(out / f"p{i:03d}.png"), page(fonts[(i + seed) % len(fonts)], seed + i))
    print(n, "pages from", len(fonts), "fonts")
