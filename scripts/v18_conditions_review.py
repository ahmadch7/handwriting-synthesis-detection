"""Task O: what the two arms of the photo-condition test do to a page, measured without any trained reader.

    python scripts/v18_conditions_review.py FONT_DIR [pages]      -> results/v18_conditions_review.json

Pages are DRAWN with open handwriting fonts (npm @fontsource, OFL). They are not handwriting and say nothing about catch rates.
They answer only: how many pages and lines does each arm keep, and does stroke sharpness alone still tell a page that came as a
3,300 pixel scan from the same page that came as a 1,024 pixel AI-sized picture?"""
import json, random, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent / "src")]
from hwsd.detector.lines import page_sharpness, normalize_text_height
from hwsd.preprocess import page_lines
from v18_degrade import degrade
from v18_photo import photo

TEXT = """The river was high after three days of rain and nobody wanted to cross the old bridge before noon. My brother carried the
lamp while I held the map under my coat. We had promised to bring the letters back by Friday and it was already late on Thursday. A dog
barked twice behind the mill then everything was quiet again. She wrote that the garden needed water, that the keys were in the blue box,
and that somebody should feed the birds. If the current doubles and the resistance stays the same the voltage must double as well. Please
remember to check every unit before you hand in the work. The second question asks for a reason, not only for a number.""".split()

CUT = {"V9": {}, "V9 + second try": {"rescue": True}, "V18": dict(rescue=True, level=True, real_holes=True, paper=True)}


def recapture(g, r):                                               # copied from scripts/v10_build.py, which cannot be imported without its data
    s = min(1.0, r.uniform(900, 1700) / max(g.shape)); g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    if r.random() < 0.5: g = cv2.GaussianBlur(g, (0, 0), r.uniform(0.3, 0.9))
    if r.random() < 0.3: g = np.clip(g.astype(np.float32) * r.uniform(0.75, 1.05) + r.uniform(-10, 10), 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, r.randint(55, 95)])[1], 0)


def draw_page(font, r):
    """A full letter page at 300 dpi: one font, wobbling lines, pen darkness and line distance at random, some ruled."""
    W, H = 2550, 3300; im = Image.new("L", (W, H), 255); d = ImageDraw.Draw(im); size = r.randint(80, 150); f = ImageFont.truetype(font, size); ink = r.randint(10, 110)
    m = r.randint(120, 330); lead = size * r.uniform(1.15, 1.8); y = r.randint(200, 420); at = r.randrange(len(TEXT)); rule = r.random() < .3; n = 0
    while y < H - 300:
        line = []; x = m + r.randint(0, 40)
        while True:
            t = TEXT[at % len(TEXT)]
            if d.textlength(" ".join(line + [t]), font=f) > W - 2 * m: break
            line.append(t); at += 1
        for t in line: d.text((x, y + r.uniform(-.05, .05) * size), t, font=f, fill=ink); x += d.textlength(t + " ", font=f) * r.uniform(.95, 1.08)
        if rule: d.line((0, y + size * 1.02, W, y + size * 1.02), fill=185, width=3)
        y += lead; n += 1
    g = np.asarray(im).astype(np.float32); g = cv2.GaussianBlur(g, (0, 0), 1.1); g = g * .95 + np.random.default_rng(r.randrange(1 << 30)).normal(0, 2.5, g.shape)
    return np.clip(g, 0, 255).astype(np.uint8), n


def one(job):
    i, font = job; cv2.setNumThreads(1); r = random.Random(f"v18-cond-{i}"); scan, n = draw_page(font, r); out = []
    small = cv2.resize(scan, None, fx=1024 / 3300, fy=1024 / 3300, interpolation=cv2.INTER_AREA)
    for size, page in (("scan", scan), ("AI size", small)):
        forms = {"as is": page, "recapture": recapture(page, r), "degrade": degrade(page, np.random.default_rng(1000 + i)), "photo": photo(page, np.random.default_rng(2000 + i))}
        for form, g in forms.items():
            for cut, kw in CUT.items():
                ls = [ln for ln in page_lines(g, **kw) if ln.shape[1] >= 96]; out.append({"page": i, "size": size, "form": form, "cut": cut, "true": n, "lines": len(ls), "px": int(sum(normalize_text_height(ln).shape[1] for ln in ls)), "sharp": page_sharpness(ls)})
    return out


def auc(a, b):
    a, b = np.array([x for x in a if x is not None]), np.array([x for x in b if x is not None]); return float(((a[:, None] > b[None]).mean() + .5 * (a[:, None] == b[None]).mean()))


if __name__ == "__main__":
    fonts = sorted(str(p) for p in Path(sys.argv[1]).glob("*/package/files/*-latin-400-normal.woff2")); N = int(sys.argv[2]) if len(sys.argv) > 2 else 96; assert len(fonts) >= 8, "fonts missing"
    with ProcessPoolExecutor(4) as ex: rows = [q for z in ex.map(one, [(i, fonts[i % len(fonts)]) for i in range(N)], chunksize=2) for q in z]
    res = {"pages": N, "fonts": len(fonts), "note": "drawn with fonts, not handwriting", "table": {}, "size_from_sharpness_auc": {}}
    for form in ("as is", "recapture", "degrade", "photo"):
        for cut in CUT:
            q = [x for x in rows if x["form"] == form and x["cut"] == cut]
            res["table"][f"{form} | {cut}"] = {s: {"4_lines": sum(x["lines"] >= 4 for x in q if x["size"] == s), "lines": sum(x["lines"] for x in q if x["size"] == s), "true": sum(x["true"] for x in q if x["size"] == s), "width_px": sum(x["px"] for x in q if x["size"] == s)} for s in ("scan", "AI size")}
            a = auc(*[[x["sharp"] for x in q if x["size"] == s and x["lines"] >= 4] for s in ("scan", "AI size")]); res["size_from_sharpness_auc"][f"{form} | {cut}"] = round(max(a, 1 - a), 3)
    pool = lambda s, parts: [x["sharp"] for x in rows if x["size"] == s and x["lines"] >= 4 and (x["form"], x["cut"]) in parts]
    now, cond = {("as is", "V9"), ("recapture", "V9")}, {("degrade", "V18"), ("photo", "V18")}
    for k, parts in (("training mix of arm now", now), ("training mix of arm conditions", cond)): a = auc(pool("scan", parts), pool("AI size", parts)); res["size_from_sharpness_auc"][k] = round(max(a, 1 - a), 3)
    Path("results/v18_conditions_review.json").write_text(json.dumps(res, indent=1) + "\n"); print(json.dumps(res, indent=1))
