"""Task 46: strokes of the real page that were carried over into an AI page, line by line.   Rules: docs/v18_kept_lines_plan.md

python scripts/v18_kept_lines.py REAL AI [LINES.json] [--out OUT.json]     one row a line; LINES.json: [[x, y, width, height], ...] on the
                                                                           levelled AI page, as page_lines(img, where={}) gives them
    from v18_kept_lines import kept_share
    shares = kept_share(real_gray, ai_gray, boxes)                         0..1 for every box: how much of its ink is found again

How: the AI line is cut into pieces about three letters wide. Each piece is looked for on the real page near its own place, at sizes 0.875 to
1.125. Where it is laid on top, columns of writing count as found only if they fit almost exactly over a long enough run. Each piece
may have moved on its own. Two writings of one word by one hand do not fit that well; the same strokes do.

python scripts/v18_kept_lines.py build UJIPENCHARS2.txt CSAFE_FOLDER [PAGES FIRST KINDS]   numbers on the build hands and build texts, to choose the limits
python scripts/v18_kept_lines.py judge UJIPENCHARS2.txt CSAFE_FOLDER       once -> results/v18_kept_lines.json"""
import json
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
SIZES = np.arange(.875, 1.1251, .0125)         # size of the AI writing / size of the real writing
REACH = 70          # how far a piece may have moved, in pixels of the AI page, beyond what the size explains
LIMIT = .15         # a line with at least this share is called copied
DIR, OUT = Path("outputs/v18/kept_lines"), Path("results/v18_kept_lines.json")
FIT, RUN, NEED = .80, .8, (.995, .02, .955, .98)          # a column fits; shortest run, in line heights; how well a run must fit: a - b * length, between c and d


# ---- the method
def ink(gray, tall):
    """Ink 0..1 without paper, shadows and ruling. tall: height of a line of writing. Ruling is what stays dark along a stretch longer
    than any stroke; it is taken one pixel wider, so that it may run a little askew."""
    from hwsd.preprocess.pipeline import flatten_illumination
    f = flatten_illumination(gray); long = lambda across, w, h: cv2.morphologyEx(cv2.erode(f, np.ones(across, np.uint8)), cv2.MORPH_CLOSE, np.ones((h, w), np.uint8), borderType=cv2.BORDER_REPLICATE)
    v = np.clip(1 - f / np.maximum(np.minimum(long((3, 1), int(1.3 * tall) | 1, 1), long((1, 3), 1, int(1.5 * tall) | 1)), .05), 0, 1); dark = v[v > .2]
    return np.clip(v / max(np.percentile(dark, 80) if len(dark) else 1, .2), 0, 1).astype(np.float32)


def patch(img, x, y, w, h):
    """img[y:y+h, x:x+w], with empty paper outside the page."""
    out = np.zeros((h, w), np.float32); a, b = max(x, 0), max(y, 0); c, d = min(x + w, img.shape[1]), min(y + h, img.shape[0])
    if c > a and d > b: out[b - y:d - y, a - x:c - x] = img[b:d, a:c]
    return out


def columns(a, b, half):
    """For every column: how well two strips of ink agree within `half` columns to both sides (correlation)."""
    k = np.ones(2 * half + 1); s = lambda v: np.convolve(v.sum(0, dtype=np.float64), k, "same"); n = np.convolve(np.full(a.shape[1], a.shape[0], float), k, "same")
    A, B = s(a), s(b); va, vb = s(a * a) - A * A / n, s(b * b) - B * B / n; return np.where((va > .5) & (vb > .5), (s(a * b) - A * B / n) / np.sqrt(np.maximum(va * vb, 1e-9)), 0)


def height(v, tall):
    """Height of a line of writing: the median box, unless the marks on the page say that the boxes hold two rows or only half a row."""
    n, _, st, _ = cv2.connectedComponentsWithStats((v > .4).astype(np.uint8), connectivity=8); st = st[1:][st[1:, 4] > 12]
    if len(st) < 10: return tall
    o = np.argsort(st[:, 3]); c = np.cumsum(st[o, 4]); h = st[o[np.searchsorted(c, c[-1] / 2)], 3]; return float(np.clip(tall, 1.2 * h, 2.4 * h))


def prepare(real, ai, boxes, k=None):
    """Both pages as ink at one working size (a line of writing becomes at most 56 pixels high), the real one in all sizes."""
    k = k or max(ai.shape) / max(real.shape)
    if k != 1: real = cv2.resize(real, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    tall = float(np.median([b[3] for b in boxes]))
    for _ in range(3):
        z = min(1., 56 / tall); small = lambda g: cv2.resize(g, None, fx=z, fy=z, interpolation=cv2.INTER_AREA) if z < 1 else g; A = ink(small(ai), tall * z); new = height(A, tall * z) / z
        if abs(new / tall - 1) < .1: break
        tall = new
    R = ink(small(real), tall * z); blur = lambda v: cv2.GaussianBlur(v, (0, 0), 1.)
    return z, tall * z, A, blur(A), [blur(cv2.resize(R, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)) for s in SIZES]


def best_place(A, Rs, low, Rlow, px, py, wide, H, reach):
    """Where a piece of the AI page fits the real page best: (agreement, number of the size, x, y), x and y to a part of a pixel."""
    t = patch(low, px // 3, py // 3, wide // 3, H // 3 + 1); seen = []; T = patch(A, px, py, wide, H)
    if t.std() < 1e-3 or T.std() < 1e-3: return None
    for i in range(0, len(SIZES), 2):          # Rs[i] is the real page at the size of the AI page; the change of size may have been about the corner, the middle of the page or the piece itself
        s = SIZES[i]; (ax, bx), (ay, by) = [(min(v), max(v)) for v in ((p, p * s, p - n / 2 * (1 - s)) for p, n in ((px, A.shape[1]), (py, A.shape[0])))]; X, Y = int(ax - reach) // 3, int(ay - reach) // 3; q = patch(Rlow[i], X, Y, int(bx - ax + 2 * reach) // 3 + t.shape[1] + 1, int(by - ay + 2 * reach) // 3 + t.shape[0] + 1)
        if q.max() < .1: continue
        _, v, _, at = cv2.minMaxLoc(cv2.matchTemplate(q, t, cv2.TM_CCOEFF_NORMED)); seen.append((v, i, (X + at[0]) * 3, (Y + at[1]) * 3))
    best = (.5,)
    for v, i, X, Y in sorted(seen, reverse=True)[:4]:
        for j in range(max(i - 1, 0), min(i + 2, len(SIZES))):
            k = SIZES[j] / SIZES[i]; u, o = int(round((X + wide / 2) * k - wide / 2)) - 6, int(round((Y + H / 2) * k - H / 2)) - 6; m = cv2.matchTemplate(patch(Rs[j], u, o, wide + 14, H + 14), T, cv2.TM_CCOEFF_NORMED); _, v, _, at = cv2.minMaxLoc(m)
            if v > best[0]: best = (v, j, u, o, m, at)
    if len(best) == 1: return None
    v, j, u, o, m, (cx, cy) = best; part = lambda p: float(np.clip(.5 * (p[0] - p[2]) / min(p[0] - 2 * p[1] + p[2], -1e-6), -.5, .5)) if len(p) == 3 else 0.
    return v, j, u + cx + part(m[cy, max(cx - 1, 0):cx + 2]), o + cy + part(m[max(cy - 1, 0):cy + 2, cx])


def pieces(raw, boxes, tall, z, A, Rs):
    """For every box its ink (a mask) and, for each piece of the line, (left, top, agreement per column, AI ink, real ink, size) at its best place."""
    third = lambda v: cv2.resize(v, (v.shape[1] // 3, v.shape[0] // 3), interpolation=cv2.INTER_AREA); low, Rlow, out = third(A), [third(v) for v in Rs], []; wide, side, H, reach = int(1.6 * tall), int(.8 * tall), int(round(tall)), int(REACH * z)
    for x, y, w, h in boxes:
        x0, y0, W, h = int(x * z), int(y * z), int(np.ceil(w * z)), int(np.ceil(h * z)); line = patch(raw, x0, y0, W, h) > .4; got = []
        for top in [(h - H) // 2] if h < 1.3 * H else np.linspace(0, h - H, int(np.ceil((h - H) / (.35 * H))) + 1).astype(int):          # a tall box (two rows, or a piece that moved up) is looked at in bands
            cols = line[max(top, 0):top + H].sum(0)
            for a in range(-wide // 4, max(W - wide // 2, 1), wide // 2):
                if cols[max(a, 0):a + wide].sum() < .6 * tall: continue
                at = best_place(A, Rs, low, Rlow, x0 + a, y0 + top, wide, H, reach)
                if at is None: continue
                _, j, u, o = at; N = wide + 2 * side; iu, io = int(np.floor(u)), int(np.floor(o)); b = cv2.warpAffine(patch(Rs[j], iu - side - 1, io - 1, N + 3, H + 3), np.float32([[1, 0, -1 - (u - iu)], [0, 1, -1 - (o - io)]]), (N, H), flags=cv2.INTER_LINEAR); g = patch(A, x0 + a - side, y0 + top, N, H); got.append((a - side, int(top), columns(g, b, max(4, int(.22 * tall))), g, b, SIZES[j]))
        out.append((line, got))
    return out


def runs(ok):
    e = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0])); return list(zip(e[::2], e[1::2]))


def found(line, got, tall, fit=None, run=None, need=None, tell=None):
    """Share of a line's ink that lies in runs of columns which fit the real page well enough for their length."""
    fit, run, (a, b, low, high) = fit or FIT, run or RUN, need or NEED; h, W = line.shape; mark = np.zeros((h, W), bool)
    for L, top, c, g, r, size in got:
        for p, q in runs(c > fit):
            P, Q = max(p + L, 0), min(q + L, W); long = (Q - P) / tall
            if long < run: continue
            f = float(np.corrcoef(g[:, p:q].ravel(), r[:, p:q].ravel())[0, 1]); yes = f >= np.clip(a - b * long, low, high)
            if tell is not None: tell.append({"from": int(P), "to": int(Q), "fit": round(f, 3), "long": round(long, 2), "size": round(float(size), 3), "kept": bool(yes)})
            if yes: mark[slice(max(top, 0), top + len(g)) if h >= 1.3 * len(g) else slice(None), P:Q] = True
    return float((mark & line).sum() / max(line.sum(), 1))


def kept_share(real, ai, boxes, k=None):
    """Share of the ink in each box (x, y, width, height on the AI page) that is found again on the real page. Both pages grey, uint8.
    k: size of the AI picture / size of the real picture; without it the longer sides are compared. Give it when the tool cut or padded the page."""
    if not len(boxes): return []
    z, tall, raw, A, Rs = prepare(real, ai, boxes, k); return [found(line, got, tall) for line, got in pieces(raw, boxes, tall, z, A, Rs)]


# ---- pages made by program: who wrote each pixel is known
num = lambda *a: zlib.crc32("|".join(map(str, a)).encode())


def hands(path):
    import v18_words_or_strokes as Q
    return Q.hands(path)          # letters, 42 hands to build, 18 to judge


def texts(part):
    """The answers of the open bank (English). Every third one is for judging only."""
    v = [x["text"].replace("~~", " ") for x in json.loads((Path(__file__).resolve().parent.parent / "data/v18_student_texts.json").read_text(encoding="utf-8")) if x["language"] == "en" and not x["worked"]]; return [t for i, t in enumerate(v) if (i % 3 == 2) == (part == "judge")]


def broken(t, n, long, hand):
    """n rows of about `long` characters this hand can write; the text starts again when it is used up."""
    w = [q for q in ("".join(c for c in a if c in hand or c.lower() in hand) for a in t.split()) if q]; out, cur, i = [], "", 0
    while len(out) < n:
        q = w[i % len(w)]; i += 1
        if cur and len(cur) + 1 + len(q) > long: out.append(cur); cur = q
        else: cur = (cur + " " + q).strip()
    return out


def style(r): return {"s": r.uniform(4.6, 7.4), "pen": r.uniform(.3, .6), "slant": r.normal(0, .12), "gap": r.uniform(.5, 1.2), "space": r.uniform(3.4, 5.2), "uneven": r.uniform(.05, .22), "drift": r.normal(0, .006), "pitch": r.uniform(13, 16)}


def write(hand, text, st, r, width, x0):
    """One row: its ink (base line at 60% of the height) and the columns of each word. Every letter is one of the hand's two samples, bent anew."""
    import v18_letters_make as M
    s = 2 * st["s"]; H = int(13 * s) * 2; page = np.zeros((H, 2 * width), np.float32); k = 3.2 / np.median([np.ptp(np.concatenate(v)[:, 1]) for c in "aeonus" for v in hand[c]]); base = .6 * H; x = 2. * x0; shape = k * np.array([[1, st["slant"]], [0, 1]]); words = []; low = np.median([np.concatenate(v)[:, 1].max() for c in "aeonus" for v in hand[c]])
    for word in text.split():
        a = x
        for c in word:
            v = hand.get(c) or hand.get(c.lower()); v = [np.asarray(q, float) - [0, low] for q in v[int(r.integers(len(v)))]]; v = [q + cv2.GaussianBlur(r.normal(0, 1, (len(q), 2)), (1, 3), .7) * .035 if len(q) > 2 else q for q in M.bend(v, r, .045)]
            im, o = M.draw(v, s, pen=st["pen"] * float(np.exp(r.normal(0, .08))), warp=shape); im = im * float(np.clip(1 - abs(r.normal(0, .11)), .4, 1)); yy, xx = int(base + o[1] + r.normal(0, st["uneven"]) * s + st["drift"] * (x - 2 * x0)), int(x); h, w = im.shape
            if yy < 0 or yy + h > H or xx < 0 or xx + w > page.shape[1]: continue
            np.maximum(page[yy:yy + h, xx:xx + w], im, out=page[yy:yy + h, xx:xx + w]); x += w - 24 + r.normal(st["gap"], .2) * s
        if x > a: words.append((int(a / 2) + 5, int(np.ceil((x - st["gap"] * s) / 2)) + 7))
        x += r.normal(st["space"], .4) * s
    return cv2.resize(page, (width, H // 2), interpolation=cv2.INTER_AREA), words


def sheet(hand, rows, st, r):
    """A page as rows: [(ink, top, words)], and its size. Wide margins leave room for growing."""
    W, pitch = int((max(map(len, rows)) * 6 + 25) * st["s"]) + 260, st["pitch"] * st["s"]; out = []
    for i, t in enumerate(rows): v, w = write(hand, t, st, r, W, 170 + int(r.normal(0, 5))); out.append((v, int(80 + i * pitch), w))
    W = min(W, max(w[-1][1] for _, _, w in out) + 210); return [(v[:, :W], t, w) for v, t, w in out], (int(80 + len(rows) * pitch * 1.1 + 13 * st["s"] + 100), W)


def scan_rows(gray, long=1400):
    """A real scan in the same form: rows of ink found by page_lines, words by the gaps."""
    from hwsd.preprocess.pipeline import binarize, page_lines
    k = long / max(gray.shape); g = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA); at = {}; L = page_lines(g, where=at); b = sorted((at[id(l)] for l in L), key=lambda q: q[1]); H = np.median([q[3] for q in b]) if b else 0; b = [q for q in b if q[3] < 1.6 * H]
    if len(b) < 7: return None
    f = ink(g, H); n, lab, s, c = cv2.connectedComponentsWithStats(cv2.dilate((f > .25).astype(np.uint8), np.ones((3, 3)))); mid = np.array([q[1] + q[3] / 2 for q in b]); row = np.abs(c[:, 1][:, None] - mid).argmin(1); near = np.abs(c[:, 1] - mid[row]) < .8 * H; out = []
    for i, q in enumerate(b):
        top, h = int(q[1] - .6 * H), int(q[3] + 1.2 * H); keep = near & (row == i) & (s[:, 3] < 2.5 * H) & (s[:, 4] > 12); keep[0] = False; v = patch(f * keep[lab], 0, top, g.shape[1], h); on = np.convolve(v.max(0) > .3, np.ones(int(.3 * H) | 1), "same") > 0; w = [(int(a), int(e)) for a, e in runs(on) if e - a > .5 * H]; out.append((v, top, w))
    return out, g.shape, float(H)


def span(words, v, share, r):
    """Words in a row (from, to) that hold about this share of the row's ink."""
    m = np.array([(v[:, a:b] > .4).sum() for a, b in words], float); m /= max(m.sum(), 1); c = np.r_[0, np.cumsum(m)]; S = [(abs(c[j] - c[i] - share), i, j) for i in range(len(m)) for j in range(i + 1, len(m) + 1)]; best = min(S)[0]; S = [q for q in S if q[0] <= max(.06, best)]; return S[r.integers(len(S))][1:]


def compose(real, new, size, plan, r, c):
    """The AI page: new rows, with pieces of the real rows in their place. plan: {row: share}. Returns (new ink, kept ink), moved and sized as c says."""
    N, K = np.zeros(size, np.float32), np.zeros(size, np.float32); put = lambda P, v, top, dx=0, dy=0: np.maximum(P, patch(v, -dx, -top - dy, size[1], size[0]), out=P)
    for i, (v, top, words) in enumerate(new):
        v = v.copy(); share = plan.get(i)
        if share is not None and real[i][2]:
            rv, rt, rw = real[i]; a, b = span(rw, rv, share, r) if share > 0 else (lambda j: (j, j + 1))(int(np.argsort([(rv[:, p:q] > .4).sum() for p, q in rw])[r.integers(len(rw) // 2, len(rw))])); mid = (a + b) // 2; parts = [(a, mid), (mid, b)] if b - a > 1 and share > .5 or c.get("local") and b - a > 1 else [(a, b)]
            for p, q in parts:
                x0, x1 = rw[p][0], rw[q - 1][1]; dx, dy = ((int(r.integers(-30, 31)), int(r.integers(-1, 2) * r.uniform(.5, 1) * min(30, .22 * c["pitch"]))) if c.get("local") else (0, 0)); m = np.zeros_like(rv); m[:, x0:x1] = rv[:, x0:x1]
                for e, f in words:
                    if e < x1 + dx + 4 and f > x0 + dx - 4: v[:, max(e - 2, 0):f + 2] = 0          # the new word makes room
                put(K, m, rt, dx, dy)
        put(N, v, top)
    s, (dx, dy), (ax, ay) = c.get("size", 1.), c.get("shift", (0, 0)), c.get("about", (0, 0)); M = np.float32([[s, 0, dx + ax * (1 - s)], [0, s, dy + ay * (1 - s)]]); return [cv2.warpAffine(P, M, size[::-1], flags=cv2.INTER_LINEAR) for P in (N, K)] if s != 1 or dx or dy else [N, K]


def paper(v, level, r, noise=2.): return np.clip(r.uniform(238, 253) - level * v + r.normal(0, noise, v.shape), 0, 255).astype(np.uint8)


def turn(img, a, fill): h, w = img.shape; return img if abs(a) < .3 else cv2.warpAffine(img, cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.), (w, h), flags=cv2.INTER_LINEAR, borderValue=fill)


def cut(ai):
    """Line boxes of a page and the angle page_lines levels it by; the boxes lie on the levelled page."""
    from hwsd.preprocess.pipeline import binarize, estimate_skew_deg, page_lines
    at = {}; L = page_lines(ai, where=at); return sorted((tuple(int(v) for v in at[id(l)][:4]) for l in L), key=lambda b: b[1]), float(estimate_skew_deg(binarize(ai)))


KINDS = ["nothing moved", "shift", "size", "pieces moved apart", "ink darker or lighter", "blur or JPEG", "ruled paper", "AI page smaller", "all together", "same words, nothing moved", "same words, all together", "real scan, all together", "real scan against itself"]
BEYOND = ["redrawn a little", "redrawn more", "turned by 1 to 2 degrees", "same words, one form a letter"]          # reported, no rule


def made(kind, U, pool, T, seed, scans=None):
    """(real page, AI page, new ink, kept ink) of one condition. The AI page is in the same hand, so clean lines are an imitation of it."""
    import v18_letters_make as M
    r = np.random.default_rng([46, num(kind), seed]); hand = U[pool[seed % len(pool)]]; hand = {q: v[:1] for q, v in hand.items()} if kind.endswith("one form a letter") else hand; st = style(r); i, j = r.permutation(len(T))[:2]; n, long = int(r.integers(9, 13)), int(r.integers(30, 43)); every = "all together" in kind; same = "same words" in kind or "itself" in kind; c = {"pitch": st["pitch"] * st["s"]}; H = 5.2 * st["s"]
    if scans:
        real, size, tall = scans[seed % len(scans)]; st["s"] = tall / 9.5; n, c["pitch"] = len(real), float(np.median(np.diff([t for _, t, _ in real]))); H = .7 * tall; long = max(12, int((size[1] - 200) / (st["s"] * 4.6)))
        new = [(v, real[(q + n // 2) % n][1], w) for q, (v, _, w) in enumerate(real)] if "itself" in kind else []          # the same person's own rows, each far from its old place: other words, real ink
        for (v, top, _), t in zip(real if not new else [], broken(T[j], n, long, hand)): a, w = write(hand, t, st, r, size[1], 90); new.append((a, int(top + .62 * len(v) - .6 * len(a)), w))
    else:
        rows = broken(T[i], n, long, hand); real, size = sheet(hand, rows, st, r); near = {**st, "s": st["s"] * r.uniform(.98, 1.02), "pen": st["pen"] * r.uniform(.9, 1.1), "slant": st["slant"] + r.normal(0, .02)}; near["pitch"] = c["pitch"] / near["s"]; new, other = sheet(hand, rows if same else broken(T[j], n, long, hand), near, r); size = (size[0], max(size[1], other[1]))
    if every or kind in ("shift",) or kind in BEYOND: c["shift"] = tuple(int(v) for v in r.integers(-30, 31, 2))
    if every or kind == "size": c["size"] = float(r.uniform(.9, 1.1)); c["about"] = [(0, 0), (size[1] / 2, size[0] / 2)][r.integers(2)]
    c["local"] = kind == "pieces moved apart" or every; o = r.permutation(n); plan = {} if same else {int(o[0]): r.uniform(.33, .5), int(o[1]): r.uniform(.5, .85), int(o[2]): 1., int(o[3]): 0}
    N, K = compose(real, new, size, plan, r, c)
    P = np.zeros(size, np.float32)
    for v, top, _ in real: np.maximum(P, patch(v, 0, -top, size[1], size[0]), out=P)
    if kind.startswith("redrawn"):          # the tool draws the same strokes again, a little differently: smooth random bending of the picture
        q = {"redrawn a little": .03, "redrawn more": .08}[kind] * 5 * st["s"]; f = lambda: (lambda z: z / z.std() * q)(cv2.GaussianBlur(r.normal(0, 1, size).astype(np.float32), (0, 0), 2.5 * st["s"])); yy, xx = np.mgrid[:size[0], :size[1]].astype(np.float32); K = cv2.remap(K, xx + f(), yy + f(), cv2.INTER_LINEAR)
    if kind.startswith("turned"): a = float(r.uniform(1, 2) * r.choice([-1, 1])); K = cv2.warpAffine(K, cv2.getRotationMatrix2D((size[1] / 2, size[0] / 2), a, 1), size[::-1]); N = cv2.warpAffine(N, cv2.getRotationMatrix2D((size[1] / 2, size[0] / 2), a, 1), size[::-1])
    level = r.uniform(130, 220); f = (r.uniform(.5, .8) if r.random() < .5 else r.uniform(1.1, 1.5)) if every or kind.startswith("ink") else 1.; real = paper(P, level, r); ai = paper(np.maximum(N * r.uniform(.9, 1.1), K), float(np.clip(level * f, 75, 245)), r)
    if kind == "ruled paper" or every and r.random() < .5: k, q = ["lined", "grey grid", "dark grid"][r.integers(3)], int(r.integers(1 << 30)); real, ai = M.on_paper(real, k, q, H), M.on_paper(ai, k, q, H)          # the very same ruling on both
    if kind.startswith("blur") or every:
        w = r.integers(3)
        if w != 1: ai = cv2.GaussianBlur(ai, (0, 0), r.uniform(.5, 1.2))
        if w != 0: ai = cv2.imdecode(cv2.imencode(".jpg", ai, [1, int(r.integers(45, 90))])[1], 0)
    if kind == "AI page smaller": f = r.uniform(.6, .85); ai, N, K = (cv2.resize(v, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) for v in (ai, N, K))
    return real, ai, N, K


def one(kind, U, pool, T, seed, scans=None):
    """A page through the whole road: cut into lines, each line with its true and its reported share."""
    import time
    real, ai, N, K = made(kind, U, pool, T, seed, scans); boxes, a = cut(ai); real, ai, N, K = turn(real, a, 255), turn(ai, a, 255), turn(N, a, 0), turn(K, a, 0); t = time.time(); got = kept_share(real, ai, boxes); t = time.time() - t; out = []
    for (x, y, w, h), s in zip(boxes, got): k = K[y:y + h, x:x + w] > .4; m = k | (N[y:y + h, x:x + w] > .4); out.append([round(float(k.sum() / max(m.sum(), 1)), 3), round(s, 3)])
    return {"kind": kind, "page": seed, "lines": out, "seconds": round(t, 2)}


def scans_of(folder, part, most):
    """Real scans with at least 7 lines page_lines can read; every second person is for judging only."""
    F = sorted(Path(folder).glob("*_s01_pLND_r01.png"))[part == "judge"::2]; out = []
    for i in np.random.default_rng(46).permutation(len(F)):
        v = scan_rows(cv2.imread(str(F[i]), 0))
        if v: out.append(v)
        if len(out) == most: break
    return out


def count(R, limit=LIMIT):
    """One row of the table. Copied: 30% of the ink or more. Clean: below 2% (a neighbour's loop may reach into the box). In between: traces."""
    L = np.array([l for q in R for l in q["lines"]], float).reshape(-1, 2); t, g = L.T; half = (t >= .3) & (t < .5); m = lambda k, v: [int((v & k).sum()), int(k.sum())]; z = t >= .02; d = np.abs(t - g)
    return {"copied lines missed": m(t >= .3, g < limit), "of these with 30 to 50%": m(half, g < limit), "clean lines lost": m(t < .02, g >= limit), "highest clean": float(g[t < .02].max()) if (t < .02).any() else None, "share within 10 points": m(z | (t < .02), d <= .1), "the same, lines with something carried over": m(z, d <= .1), "one-word traces seen (any share above 0)": m(z & (t < .3), g > 0), "traces called copied": m(z & (t < .3), g >= limit), "seconds a page": round(float(np.mean([q["seconds"] for q in R])), 2)}


def short(k, c): return f"{k:28s} missed %d of %d (30-50%%: %d of %d)  lost %d of %d, highest {c['highest clean']}  within 10 points %d of %d, with something carried %d of %d  traces seen %d of %d, called copied %d of %d  {c['seconds a page']} s" % tuple(v for q in c.values() if isinstance(q, list) for v in q)


def build(uji, folder, pages=12, first=1000, kinds=None):
    cv2.setNumThreads(1); U, B, _ = hands(uji); T = texts("build"); S = scans_of(folder, "build", 36)
    for k in kinds.split("+") if kinds else KINDS + BEYOND: print(short(k, count([one(k, U, B, T, int(first) + i, S if "scan" in k else None) for i in range(int(pages))])), flush=True)


PAGES = 36          # a condition: two pages from each of the 18 hands


def judge(uji, folder):
    """Once. Every condition is saved as soon as it is done, so that a stop loses little; the limits above are not touched afterwards."""
    assert not OUT.exists(), "judged already"
    cv2.setNumThreads(1); U, _, J = hands(uji); T = texts("judge"); S = scans_of(folder, "judge", PAGES); DIR.mkdir(parents=True, exist_ok=True); R = {}
    for k in KINDS + BEYOND:
        f = DIR / f"{k}.json"
        if not f.exists(): f.write_text(json.dumps([one(k, U, J, T, i, S if "scan" in k else None) for i in range(PAGES)]))
        R[k] = json.loads(f.read_text()); print(short(k, count(R[k])), flush=True)
    OUT.write_text(json.dumps(verdict(R), indent=1) + "\n"); print(json.dumps(verdict(R)["rules"], indent=1))


def verdict(R):
    """The rules of the plan, on the conditions of KINDS; BEYOND is only counted."""
    C = {k: count(v) for k, v in R.items()}; every = count([q for k in KINDS for q in R[k]]); part = lambda q: q[0] / q[1] if q[1] else None; of = lambda name, better: {k: round(part(C[k][name]), 4) for k in KINDS if C[k][name][1]}; miss, lost, near = of("copied lines missed", 0), of("clean lines lost", 0), of("the same, lines with something carried over", 1)
    rules = {"1 at least 95% of the copied lines found, in every condition": max(miss.values()) <= .05, "1b at least 95% of those with 30 to 50% found, all conditions": part(every["of these with 30 to 50%"]) <= .05, "2 at most 2% of the clean lines lost, in every condition": max(lost.values()) <= .02, "3 share within 10 points for 90% of the lines with something carried over, all conditions": part(every["the same, lines with something carried over"]) >= .9, "4 at most 5 seconds a page": max(C[k]["seconds a page"] for k in KINDS) <= 5}
    return {"passed": bool(all(rules.values())), "rules": {k: bool(v) for k, v in rules.items()}, "worst": {"missed": max(miss.items(), key=lambda q: q[1]), "lost": max(lost.items(), key=lambda q: q[1]), "within 10 points, with something carried": min(near.items(), key=lambda q: q[1])}, "limit": LIMIT, "pages a condition": PAGES, "all conditions": every, "conditions": C, "lines": {k: [q["lines"] for q in v] for k, v in R.items()}}


def pair(real, ai, lines=None, out=None):
    """One real page and one AI page from files: a row a line, then everything as JSON."""
    R, A = cv2.imread(str(real), 0), cv2.imread(str(ai), 0)
    if R is None or A is None: raise SystemExit("cannot read " + str(real if R is None else ai))
    boxes, a = cut(A)
    if lines: boxes = [tuple(int(v) for v in b[:4]) for b in json.loads(Path(lines).read_text())]
    got = [round(s, 3) for s in kept_share(turn(R, a, 255), turn(A, a, 255), boxes)]; res = {"limit": LIMIT, "turned by": a, "lines": [{"line": i + 1, "box": list(b), "kept": s, "copied": s >= LIMIT} for i, (b, s) in enumerate(zip(boxes, got))]}
    for q in res["lines"]: print(f"line {q['line']:3d}  at {q['box']}  kept {100 * q['kept']:5.1f}%  {'COPIED' if q['copied'] else 'a trace' if q['kept'] else ''}")
    print(json.dumps(res))
    if out: Path(out).write_text(json.dumps(res, indent=1) + "\n")
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] in ("build", "judge"): globals()[a[0]](*a[1:])
    elif len(a) < 2: raise SystemExit(__doc__)
    else: o = a.index("--out") if "--out" in a else len(a); pair(*a[:2], *(a[2:3] if o > 2 else []), out=a[o + 1] if o < len(a) else None)
