"""Controls for study 2: pages set in a handwriting font, and pages with pasted letters (UJI pen strokes, CC BY 4.0)."""
import re
from pathlib import Path

import cv2
import numpy as np

TEXTS = ["Our London business is good, but Vienna and Berlin are quiet. Mr. D. Lloyd has gone to Switzerland and I hope for good news. He will be there for a week at 1496 Zermott Street and then goes to Turin and Rome and will join Colonel Parry and arrive at Athens, Greece, November 27 or December 2. Letters there should be addressed King James Blvd. 3580. We expect Charles E. Fuller Tuesday.",
         "Within a short time she was walking briskly toward the Emerald City, her silver shoes tinkling merrily on the hard, yellow roadbed. The sun shone bright and the birds sang sweet and Dorothy did not feel nearly as bad as you might think a little girl would who had been suddenly whisked away from her own country and set down in the midst of a strange land."]


def rows_of(text, width):
    out, cur = [], ""
    for w in text.split():
        if cur and len(cur) + 1 + len(w) > width: out.append(cur); cur = w
        else: cur = (cur + " " + w).strip()
    return out + [cur]


def font_page(ttf, text, size=88, tilt=0., seed=0):
    """A typed page; tilt > 0: every row a little rotated, the way scripts imitate a hand."""
    from PIL import Image, ImageDraw, ImageFont
    f, r = ImageFont.truetype(str(ttf), size), np.random.default_rng(seed); rows = rows_of(text, 42); page = np.full((200 + len(rows) * int(size * 1.6), 2500), 255, np.uint8)
    for i, t in enumerate(rows):
        im = Image.new("L", (2500, size * 3), 255); ImageDraw.Draw(im).text((150, size // 2), t, 40, font=f); a = np.array(im)
        if tilt: a = cv2.warpAffine(a, cv2.getRotationMatrix2D((1250, size), r.normal(0, tilt), 1), (2500, size * 3), borderValue=255)
        y = 80 + i * int(size * 1.6); s = page[y:y + size * 3]; np.minimum(s, a[:len(s)], out=s)
    return page


def uji(path):
    """{writer: {char: [strokes of sample 1, strokes of sample 2]}} in millimetres"""
    out, cur = {}, None
    for ln in Path(path).read_text("latin1").splitlines():
        m = re.match(r"WORD (\S+) (\w+?)_(UJI|UPV)_(W\d+)-(\d+)", ln)
        if m: cur = []; out.setdefault(f"{m[2]}_{m[3]}_{m[4]}", {}).setdefault(m[1], []).append(cur)
        elif "POINTS" in ln: v = np.array(ln.split("#")[1].split(), float) / 100; cur.append(v.reshape(-1, 2))
    return out


def draw(strokes, scale=16., pen=.45, warp=None, grow=0):
    """Strokes in mm -> ink picture (0..1) and the place of its top left corner, in pixels."""
    pts = [s @ (warp if warp is not None else np.eye(2)).T * scale for s in strokes]; al = np.concatenate(pts); o = np.floor(al.min(0)) - 12; n = (np.ceil(al.max(0)) + 12 - o).astype(int)
    im = np.zeros((n[1], n[0]), np.uint8)
    for s in pts: q = np.round((s - o) * 16).astype(np.int32)[:, None]; cv2.polylines(im, [np.concatenate([q, q])] if len(q) == 1 else [q], False, 255, max(1, int(round(pen * scale))), cv2.LINE_AA, 4)
    return cv2.GaussianBlur(im, (0, 0), .8).astype(np.float32) / 255, o


def bend(strokes, r, how):
    """The same smooth random bending for all strokes of one letter; how: typical shift as a share of the letter height."""
    al = np.concatenate(strokes); c, k = al.mean(0), 2 * np.pi / max(np.ptp(al, 0).max(), 1); A = r.normal(0, how / np.sqrt(2) * np.ptp(al, 0).max(), (2, 4)); P = r.uniform(0, 6.28, (2, 4))
    f = lambda v: np.stack([sum(A[d, i] * np.sin(k * (.5 + .5 * (i // 2)) * (v - c)[:, i % 2] + P[d, i]) for i in range(4)) / np.sqrt(2) for d in (0, 1)], 1)
    return [s + f(s) for s in strokes]


def pasted_page(letters, text, variants=2, jitter=0., seed=0, scale=9., bent=0., unique=0., gap=1., uneven=.15):
    """A page put together from one person's single letters. jitter: random size, slant and height changes of every copy; bent: see bend();
    unique: this share of the letters gets no twin (a large alphabet, rare letters), spread through the words;
    gap: space between letters in mm, below about 0.3 many touch; uneven: how far letters jump off the line, in mm."""
    r = np.random.default_rng(seed); rows = rows_of(text, 44); page = np.zeros((300 + len(rows) * int(15 * scale), 2700), np.float32); x_h = np.median([np.ptp(np.concatenate(s)[:, 1]) for c in "aeonus" for s in letters[c]])
    k = 3.2 / x_h
    for i, t in enumerate(rows):
        x, y = 130 + r.normal(0, 12), 60 + i * 15 * scale
        for c in t:
            if c == " ": x += r.normal(4.2, .5) * scale; continue
            s = letters.get(c) or letters.get(c.lower())
            if not s: continue
            v = s[r.integers(min(variants, len(s)))]; v = bend(v, r, .15) if unique and r.random() < unique else bend(v, r, bent) if bent else v; W = k * np.array([[np.exp(r.normal(0, jitter)), r.normal(0, jitter)], [0, np.exp(r.normal(0, jitter))]]); im, o = draw(v, scale, warp=W)
            yy, xx = int(y + o[1] + r.normal(0, uneven) * scale), int(x); h, w = im.shape
            if yy < 0 or yy + h > page.shape[0] or xx + w > page.shape[1]: continue
            np.maximum(page[yy:yy + h, xx:xx + w], im, out=page[yy:yy + h, xx:xx + w]); x += w - 24 + r.normal(gap, .25) * scale
    return (255 - 215 * page).astype(np.uint8)


CAPTURES = ["as is", "scan noise", "blur", "half size", "small", "phone 1", "phone 2", "faded"]


def capture(g, kind, seed=0):
    """Simulated captures, the same for human and artificial pages. "small": letters about 20 pixels high, like many AI images."""
    from v18_warning_check import photo
    r = np.random.default_rng(seed)
    if kind == "as is": return g
    if kind == "scan noise": return np.clip(cv2.GaussianBlur(g, (0, 0), .9) + r.normal(0, 6, g.shape), 0, 255).astype(np.uint8)
    if kind == "blur": return cv2.GaussianBlur(g, (0, 0), 2)
    if kind == "half size": return cv2.imdecode(cv2.imencode(".jpg", cv2.resize(g, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), [1, 70])[1], 0)
    if kind == "small": f = 1000 / max(g.shape); return cv2.imdecode(cv2.imencode(".jpg", cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), [1, 85])[1], 0)
    if kind in ("phone 1", "phone 2"): return cv2.cvtColor(photo(g, int(kind[-1]), seed), cv2.COLOR_BGR2GRAY)
    if kind == "faded": return np.clip(255 - (255. - g) * .5 + r.normal(0, 3, g.shape), 0, 255).astype(np.uint8)
    raise ValueError(kind)


def scan_pasted_page(gray, detail, letter_of, text, variants=3, jitter=.04, seed=0):
    """Pasted letters with real scanned ink: single letters cut out of one person's page (found by aligning the known text)."""
    p, r = detail["p"], np.random.default_rng(seed); H = p["H"]; bank = {}
    for row in p["rows"]:
        base = np.median((p["y"] + p["h"])[row])
        for i in row:
            c = letter_of.get(i)
            if c is None or i not in p["shapes"]: continue
            x, y, w, h = (int(p[k][i]) for k in "xywh"); q = 255. - gray[max(y - 2, 0):y + h + 2, max(x - 2, 0):x + w + 2]
            n, lab, st, _ = cv2.connectedComponentsWithStats((q > .4 * q.max()).astype(np.uint8), connectivity=8); big = 1 + np.argmax(st[1:, 4]); q = q * cv2.dilate((lab == big).astype(np.uint8), np.ones((3, 3)))
            bank.setdefault(c.lower(), []).append((q, y + h - base))
    rows = rows_of(text, 42); page = np.zeros((int((len(rows) * 2.6 + 4) * H), int(70 * H)), np.float32); used = 0
    for i, t in enumerate(rows):
        x = 2 * H
        for c in t.lower():
            if c == " ": x += r.normal(1., .12) * H; continue
            if c not in bank: x += .5 * H; continue
            q, low = bank[c][r.integers(min(variants, len(bank[c])))]; q = cv2.resize(q, None, fx=float(np.exp(r.normal(0, jitter))), fy=float(np.exp(r.normal(0, jitter))), interpolation=cv2.INTER_LINEAR)
            h, w = q.shape; y0, x0 = int((i * 2.6 + 3) * H + low - h + r.normal(0, .06) * H), int(x)
            if y0 < 0 or x0 + w >= page.shape[1] or y0 + h >= page.shape[0]: continue
            np.maximum(page[y0:y0 + h, x0:x0 + w], q, out=page[y0:y0 + h, x0:x0 + w]); x += w + r.normal(.18, .05) * H; used += 1
    return (255 - page[:, :int((x if len(rows) == 1 else page.shape[1]))]).clip(0, 255).astype(np.uint8) if used > 80 else None


PRINT = ["Name of the student and date of the test, please write clearly", "Copy the text below in your normal handwriting. Do not use capital letters only.", "Question 2. Explain in your own words what the author means, and give one example from the text.",
         "This form is part of a study. Your answers are stored without your name and are used for research only.", "School of Languages and Sciences, Department of Education", "Write between the lines and stay inside the box. Thank you for taking part in the test."]


def print_block(ttf, rows, size, width):
    from PIL import Image, ImageDraw, ImageFont
    f = ImageFont.truetype(str(ttf), size); im = Image.new("L", (width, int(size * 1.5 * len(rows)) + size), 255); d = ImageDraw.Draw(im)
    for i, t in enumerate(rows): d.text((int(.06 * width), size // 2 + int(i * size * 1.5)), t, 35, font=f)
    return np.array(im)


def with_print(gray, ttf, layout, size=44, seed=0):
    """Printed text added to a page the way forms and worksheets have it; the page's own ink is not changed."""
    r = np.random.default_rng(seed); w = gray.shape[1]; pick = lambda n: [PRINT[i] for i in r.permutation(len(PRINT))[:n]]; block = lambda n: print_block(ttf, pick(n), size, w)
    if layout == "header": out = [block(4), gray]
    elif layout == "header and footer": out = [block(3), gray, block(2)]
    elif layout == "worksheet":                                              # questions between the written rows, at the emptiest places
        ink = (gray < 150).sum(1).astype(float); ink = np.convolve(ink, np.ones(9) / 9, "same"); rows = np.where(ink > 0)[0]; a, b = rows[0], rows[-1]; cuts = [c0 + int(np.argmin(ink[c0:c0 + (b - a) // 6])) for c0 in (a + (b - a) // 4, a + (b - a) // 2)]
        out = [block(1), gray[:cuts[0]], block(1), gray[cuts[0]:cuts[1]], block(2), gray[cuts[1]:]]
    elif layout == "label": lab = print_block(ttf, ["Answer:", "(use the", "back page", "if needed)", "Points:", "Teacher:"], size, 420); left = np.full((gray.shape[0], 420), 255, np.uint8); k = min(len(left), len(lab)); left[:k] = lab[:k]; return np.hstack([left, gray])
    else: raise ValueError(layout)
    return np.vstack(out)


LAYOUTS = ["header", "header and footer", "worksheet", "label"]


PAPERS = ["plain", "lined", "grey grid", "dark grid", "broken grid", "dotted"]


def on_paper(gray, kind, seed=0, letter=None):
    """The same writing on ruled, squared or dotted paper. letter: letter height in pixels, one square is 1.1 to 2 letters high."""
    if kind == "plain": return gray
    r = np.random.default_rng(seed); h, w = gray.shape; H = letter or .015 * h; step = float(r.uniform(1.1, 2.) * H) * (1.6 if kind == "lined" else 1); level = {"lined": r.uniform(150, 200), "grey grid": r.uniform(165, 205), "dark grid": r.uniform(90, 145), "broken grid": r.uniform(110, 170), "dotted": r.uniform(90, 160)}[kind]
    t = max(1, int(round(H * r.uniform(.03, .07)))); p = np.full((h, w), 255, np.uint8); ys, xs = np.arange(r.uniform(0, step), h, step).astype(int), np.arange(r.uniform(0, step), w, step).astype(int)
    if kind == "dotted":
        for y in ys: p[y:y + 2 * t][:, np.concatenate([xs + i for i in range(2 * t)]).clip(0, w - 1)] = level
    else:
        for y in ys: p[y:y + t] = level
        if kind != "lined":
            for x in xs: p[:, x:x + t] = level
    if kind == "broken grid": m = cv2.resize(r.random((h // 12 + 1, w // 12 + 1)).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR); p[m > .55] = 255          # worn print: the lines fall to pieces
    p = cv2.warpAffine(p, cv2.getRotationMatrix2D((w / 2, h / 2), r.uniform(-.8, .8), 1), (w, h), borderValue=255); return (gray.astype(np.uint16) * cv2.GaussianBlur(p, (0, 0), .8) // 255).astype(np.uint8)
