"""V19 task 58, the study of scripts/v19_letters.py: honest pages wrongly flagged, pasted pages caught.  (docs/v19_letters_plan.md)

python scripts/v19_letters_study.py split            who builds, who sets the limit, who judges -> results/v19_letters_writers.json
python scripts/v19_letters_study.py fit              weights and limit from build and limit people
python scripts/v19_letters_study.py first            part 1, the small judging, once -> results/v19_letters_first.json
python scripts/v19_letters_study.py report           the tables from the result files

This file also makes the pages: a letter bank cut from one person's own scanned ink, and a text set from it."""
import json, multiprocessing, sys, time, zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)
CORES = 4
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import v18_letters as L  # noqa: E402
import v18_letters_make as M  # noqa: E402
import v18_letters_truth as T  # noqa: E402

WRITERS = ROOT / "results/v19_letters_writers.json"
TEXTS = ["Dear Anna, thank you for the letter and for the photos of the garden. We were in the mountains for nine days and it rained on seven of them, but the children did not mind at all. They built a small dam in the stream behind the house and then they were sad when the water took it away. My brother came on Sunday with his new car and we went to the lake together. The water was cold, so only he went in. I read two books and slept more than I have slept since the winter. On the last evening we had dinner on the terrace and watched the lights in the valley. Please tell your mother that the cake was very good and that I still need the recipe.",
         "The heart is a muscle that pumps blood through the whole body. It has four chambers. The two upper ones receive the blood and the two lower ones send it out again. Blood that comes back from the body is dark because it has little oxygen left. It is sent to the lungs first, where it takes in new oxygen, and then it returns to the left side of the heart. From there it is pumped into the large artery and reaches every part of the body. At rest the heart beats about seventy times a minute, and when we run it can beat more than twice as fast. Training makes the heart stronger, so that it needs fewer beats for the same work.",
         "I think that schools should start later in the morning. Most students of our age do not fall asleep before eleven, and when the bus leaves at seven they have slept too little. In the first lesson half of the class is still tired and nobody wants to answer. Some parents say that we should just go to bed earlier, but that does not work for everyone. Other people say that the day would end too late and that there would be no time for sport. This is a good point, but one lesson could be moved to the afternoon. In the end it is better to have six hours in which we learn something than seven hours in which we only sit there.",
         "First we put the three glasses on the table and filled them with the same amount of water. Then we added one spoon of salt to the second glass and three spoons to the third. After that we placed an egg in each of the glasses. In the first one the egg sank to the bottom at once. In the second one it also sank, but more slowly. In the third glass the egg was floating near the surface. This happens because salt makes the water denser, and a thing floats when it is lighter than the water it pushes away. We did the test two times and the result was the same. One mistake could be that the spoons were not all full in the same way.",
         "When the old man opened the door there was nobody outside. He looked along the street in both directions, then he saw the small box on the step. It was tied with a red string and had no name on it. He took it in, set it down between the bread and the lamp, and sat there for a long time without touching it. Nobody had sent him anything since his sister moved to the coast. At last he cut the string with the bread knife. Inside there was a key and a note with an address he had not read for thirty years. He put on his coat again, although it had started to snow, and he left the lamp burning on the table."]
BUILD = set(json.loads(WRITERS.read_text())["split"]["build"]) | set(json.loads(WRITERS.read_text())["split"]["limit"]) if WRITERS.exists() else set()         # their old number is not needed
CHANGE = {"exact": None, "moved": 0., "bend 1": .01, "bend 2": .02, "bend 4": .04, "bend 6": .06, "bend 10": .10}
CAPTURES = ["as is", "scan noise", "blur 0.4", "blur 0.7", "blur 1", "blur 2", "half size", "small", "chat twice", "photo 1", "photo 2", "photo 3", "faded", "pencil"]
seed = lambda *a: zlib.crc32(repr(a).encode())  # noqa: E731


def split():
    """The people of the letter studies of V18 build. The other 275 are drawn by lot: 30 judge the small study, 120 set the limit, 125 judge the full one."""
    old = json.loads((ROOT / "results/v18_letters_writers.json").read_text())["split"]; one = json.loads((ROOT / "results/v18_csafe_writers.json").read_text())["split"]
    build = sorted(set(sum(old.values(), [])) | set(sum(one.values(), []))); rest = sorted({f.name[:5] for f in (ROOT / "data/csafe").glob("*.png")} - set(build)); p = [rest[i] for i in np.random.default_rng(seed("v19-letters")).permutation(len(rest))]
    return {"build": build, "small judging": sorted(p[:30]), "limit": sorted(p[30:150]), "full judging": sorted(p[150:])}


def people(part): return json.loads(WRITERS.read_text())["split"][part]


def files(w): return sorted([*(ROOT / "data/csafe").glob(f"{w}_*.png"), *(ROOT / "data/csafe_new").glob(f"{w}_*.png")])


# ---------------------------------------------------------------- letters cut from one person's pages

def letters_of(f, boxes=False):
    """[(letter, ink 0..1, bottom of the letter under the base line in pixels, letter height of the page)] of one page with known text; boxes: the place instead of the shape"""
    keep = T.CH, T.N, T.SPACE, T.WIDE, T.TALL, T.LOW
    if "pWOZ" in f.name:
        ch, sp = [], []
        for q in ([c for c in w if c.isalnum()] for w in M.TEXTS[1].split()): ch += q; sp += [False] * (len(q) - 1) + [True]
        T.CH, T.N, T.SPACE = ch, len(ch), np.array(sp); T.WIDE = np.array([.35 if c in "il1jIt" else 1.5 if c in "mwMW" else 1.1 if c.isupper() else .8 for c in ch]); T.TALL = np.array([c.isupper() or c in "bdfhklt0123456789" for c in ch]); T.LOW = np.array([c in "gjpqy" for c in ch])
    try:
        g = cv2.imread(str(f), 0); p = L.pieces(g); got = T.align(p) if p else {}
    finally: T.CH, T.N, T.SPACE, T.WIDE, T.TALL, T.LOW = keep
    if len(got) < 40: return []
    a = L.estimate_skew_deg(L.binarize(L.even_ink(g))); h, w = g.shape
    if abs(a) >= .3: g = cv2.warpAffine(g, cv2.getRotationMatrix2D((w / 2, h / 2), a, 1), (w, h), borderValue=255)
    q = np.clip(1 - g / np.maximum(cv2.medianBlur(cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((61, 61), np.uint8)), 21), 1.), 0, 1); dark = max(np.percentile(q[q > .25], 50), .3) if (q > .25).any() else .5; H = p["H"]; out = []
    for r in p["rows"]:
        B = p["y"][r] + p["h"][r]; base = lambda x: np.median(B[np.argsort(abs(p["x"][r] - x))[:7]])
        for i in r:
            c = got.get(i)
            if c is None or i not in p["shapes"]: continue
            x0, y0, x1, y1 = int(p["x"][i]) - 3, int(p["y"][i]) - 3, int(p["x"][i] + p["w"][i]) + 3, int(p["y"][i] + p["h"][i]) + 3; up = int(.9 * H) if c in "ij" else 0
            if x0 < 0 or y0 - up < 0 or y1 > h or x1 > w: continue
            box = q[y0 - up:y1, x0:x1]; n, lab, st, cen = cv2.connectedComponentsWithStats((box > .45 * dark).astype(np.uint8), connectivity=8)
            if n < 2: continue
            k = 1 + int(np.argmax(st[1:, 4])); use = [k] + [j for j in range(1, n) if j != k and up and cen[j][1] < st[k, 1] and st[j, 4] > 8 and st[j, 3] < .6 * H]
            m = cv2.dilate(np.isin(lab, use).astype(np.uint8), np.ones((5, 5), np.uint8)); im = (box * m).astype(np.float32); ys = np.where(im.max(1) > .1)[0]; xs = np.where(im.max(0) > .1)[0]
            if len(ys) < 5 or len(xs) < 3: continue
            out.append((c, im[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1], float(y0 - up + ys[-1] + 1 - base(x0)), H, (x0, y0 - up, x1, y1) if boxes else p["shapes"][i][0]))
    return out


def bank(w, cache=ROOT / "outputs/v19/bank"):
    """{letter: [(ink, drop)]} from all pages of one person, the clearest first: an example far from the middle of its letter is probably another letter."""
    f = cache / f"{w}.npz"
    if f.exists(): return np.load(f, allow_pickle=True)["b"].item()
    raw = {}
    for p in files(w):
        for c, im, low, H, v in letters_of(p): raw.setdefault(c, []).append((im, low, H, v))
    b = {"size": float(np.median([H for q in raw.values() for _, _, H, _ in q])) if raw else 0}
    for c, q in raw.items():
        V = np.stack([v for *_, v in q]); d = np.sqrt(np.maximum(0, 2 - 2 * V @ V.T)); mid = int(np.argmin(np.median(d, 1))); far = d[mid]
        good = [i for i in np.argsort(far) if far[i] < .8]; b[c] = [(q[i][0], q[i][1]) for i in good]
    cache.mkdir(parents=True, exist_ok=True); tmp = f.with_suffix(f".{time.time_ns()}.npz"); np.savez_compressed(tmp, b=np.array(b, object)); tmp.rename(f); return b


def rich(b): return sum(bool(b.get(c)) for c in "aenotsrhid") >= 9 and sum(len(v) for k, v in b.items() if k != "size") >= 60


# ---------------------------------------------------------------- setting a text from them

def alter(im, r, bend, calm=False):
    """One copy changed a little: size 4%, slant 3%, tilt 1.5 degrees, stroke width, ink, and smooth bending (share of the letter's size, root mean square)."""
    h, w = im.shape; pad = int(.2 * max(h, w)) + 3; q = cv2.copyMakeBorder(im, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0); S = float(max(h, w)); cy, cx = q.shape[0] / 2, q.shape[1] / 2
    y, x = np.mgrid[:q.shape[0], :q.shape[1]].astype(np.float32); u, v = x - cx, y - cy; a = r.normal(0, np.radians(1.5)); sx, sy, k = np.exp(r.normal(0, .04)), np.exp(r.normal(0, .04)), r.normal(0, .03)
    X = (np.cos(a) * u + np.sin(a) * v) / sx + k * v; Y = (-np.sin(a) * u + np.cos(a) * v) / sy
    if bend:
        A = r.normal(0, bend / np.sqrt(2) * S, (2, 4)); P = r.uniform(0, 6.28, (2, 4)); z = 2 * np.pi / S; f = [sum(A[d, i] * np.sin(z * (.5 + .5 * (i // 2)) * (u, v)[i % 2] + P[d, i]) for i in range(4)) / np.sqrt(2) for d in (0, 1)]; X, Y = X + f[0] - np.mean(f[0]), Y + f[1] - np.mean(f[1])
    q = cv2.remap(q, (X + cx).astype(np.float32), (Y + cy).astype(np.float32), cv2.INTER_LINEAR); t = r.uniform(-.5, .5); e = (cv2.dilate if t > 0 else cv2.erode)(q, np.ones((3, 3), np.uint8)); q = (1 - abs(t)) * q + abs(t) * e
    return np.clip(q * r.uniform(.8, 1.15), 0, 1), pad


def paper_of(w, shape, r):
    """Empty paper of a real scan of this person: its own light and grain, never the same place twice."""
    g = cv2.imread(str(files(w)[int(r.integers(len(files(w))))]), 0); m = cv2.dilate((g < .9 * np.median(g)).astype(np.uint8), np.ones((9, 9), np.uint8)); flat = cv2.medianBlur(cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((61, 61), np.uint8)), 21).astype(np.float32); res = np.where(m > 0, 0, g - flat)
    big = cv2.resize(flat, (shape[1], shape[0])); ty, tx = -(-shape[0] // g.shape[0]), -(-shape[1] // g.shape[1]); z = np.tile(res, (ty, tx)) if ty * tx > 1 else res; oy, ox = int(r.integers(z.shape[0] - shape[0] + 1)), int(r.integers(z.shape[1] - shape[1] + 1)); return big + z[oy:oy + shape[0], ox:ox + shape[1]]


def rows_for(text, width, lines):
    rows = M.rows_of(text, width); return [rows[i % len(rows)] for i in range(lines)] if len(rows) < lines else rows[:lines]


def pasted(w, k, change, lines=15, no=0, joined=False, full=False):
    """A page set from k examples a letter of person w. Base line, gaps and word gaps move; some letters touch, as in a real hand. joined: strokes drawn from letter to letter."""
    b = bank(w)
    if not rich(b): return None
    r = np.random.default_rng(seed("paste", w, k, change, lines, no, joined)); H = b["size"]; pick = {c: [v[i] for i in r.permutation(min(len(v), 2 * k + 2))[:k]] for c, v in b.items() if c != "size" and v}; rows = rows_for(TEXTS[seed(w, no) % len(TEXTS)], int(r.integers(38, 50)), lines)
    step = r.uniform(2.1, 2.9) * H; gap, space = r.uniform(.05, .22), r.uniform(.8, 1.2); Wd = int(max(len(t) for t in rows) * 1.25 * H + 6 * H); page = np.zeros((int((len(rows) + 2) * step + 3 * H), Wd), np.float32); tilt = r.normal(0, .004); used = total = 0; right = 0
    for i, t in enumerate(rows):
        x, y0, wob = 2 * H + r.normal(0, .3) * H, 2 * H + (i + 1) * step + r.normal(0, .06) * H, 0.
        end = None
        for c in t:
            if c == " ": x += r.normal(space, .15) * H; end = None; continue
            v = pick.get(c) or pick.get(c.swapcase()); total += c.isalpha()
            if not v:
                if c in ".,": cv2.circle(page, (int(x + .1 * H), int(y0)), max(2, int(.05 * H)), .8, -1); x += .3 * H
                continue
            im, low = v[int(r.integers(len(v)))]; pad = 0
            if change != "exact": im, pad = alter(im, r, CHANGE[change])
            wob = .8 * wob + r.normal(0, .03) * H; h, wd = im.shape; yy = int(round(y0 + tilt * x + wob + low - h + pad)); xx = int(round(x - pad))
            if yy < 0 or xx < 0 or yy + h > page.shape[0] or xx + wd > Wd: continue
            np.maximum(page[yy:yy + h, xx:xx + wd], im, out=page[yy:yy + h, xx:xx + wd]); used += c.isalpha()
            if joined:
                ys, xs = np.where(im > .5 * im.max()); body = ys > h - pad - .75 * H if low < .2 * H else np.ones(len(ys), bool)
                if body.any():
                    ys, xs = ys[body], xs[body]; a, z = np.argmin(xs), np.argmax(xs); start, stop = (xx + xs[a], yy + ys[a]), (xx + xs[z], yy + ys[z])
                    if end is not None:
                        s = np.linspace(0, 1, 16); mid = (.5 * (end[0] + start[0]), max(end[1], start[1]) + .08 * H); cur = np.stack([(1 - s) ** 2 * end[j] + 2 * s * (1 - s) * mid[j] + s * s * start[j] for j in (0, 1)], 1); lay = np.zeros((int(3 * H), int(3 * H)), np.uint8); o = np.array([min(end[0], start[0]) - H, min(end[1], start[1]) - H]).astype(int); o = np.maximum(o, 0)
                        cv2.polylines(lay, [np.round((cur - o) * 16).astype(np.int32)[:, None]], False, 210, max(2, int(round(.09 * H))), cv2.LINE_AA, 4); s_ = page[o[1]:o[1] + lay.shape[0], o[0]:o[0] + lay.shape[1]]; np.maximum(s_, lay[:s_.shape[0], :s_.shape[1]] / 255., out=s_)
                    end = stop
            x += wd - 2 * pad + r.normal(gap, .07) * H; right = max(right, x)
    page = page[:, :int(min(Wd, right + 2 * H))]; page = cv2.GaussianBlur(page, (0, 0), .5); out = np.clip(paper_of(w, page.shape, r) * (1 - .97 * page), 0, 255).astype(np.uint8)
    return (out, {"letters": used, "wanted": total, "H": H}) if full else out


# ---------------------------------------------------------------- honest pages that look most like pasting: all ink real, no stroke used twice

PRINT = ["/usr/share/fonts/truetype/" + f for f in ("dejavu/DejaVuSans.ttf", "liberation/LiberationSerif-Regular.ttf", "liberation/LiberationSans-Regular.ttf", "crosextra/Carlito-Regular.ttf", "freefont/FreeSerif.ttf", "dejavu/DejaVuSansMono.ttf")]
HARD = ["letter drill", "same word again", "same text twice", "heading and lines", "form, short answer", "worksheet", "squared paper", "list", "table"]


def words_of(f, want=("the", "and", "was", "she", "for", "her", "are", "then", "there")):
    """{word: [ink pictures]}: neighbouring marks that were aligned with the letters of one of these words"""
    got = []
    for c, im, low, H, box in letters_of(f, boxes=True): got.append((c, box, H))
    out, i = {}, 0
    while i < len(got):
        for w in sorted(want, key=len, reverse=True):
            q = got[i:i + len(w)]
            if "".join(c for c, *_ in q).lower() == w and all(0 <= b[1][0] - a[1][2] < .6 * a[2] and abs(b[1][3] - a[1][3]) < .8 * a[2] for a, b in zip(q, q[1:])): out.setdefault(w, []).append((min(b[0] for _, b, _ in q), min(b[1] for _, b, _ in q), max(b[2] for _, b, _ in q), max(b[3] for _, b, _ in q))); i += len(w) - 1; break
        i += 1
    return out


def set_rows(w, rows, H, r, gap, width=36):
    """Real ink pictures (ink 0..1, drop) in rows on the person's own paper"""
    step = 2.5 * H; page = np.zeros((int((len(rows) + 2) * step + 3 * H), int(width * H)), np.float32); right = 0
    for i, row in enumerate(rows):
        x = 2 * H + r.normal(0, .3) * H
        for im, low in row:
            h, wd = im.shape; yy, xx = int(2 * H + (i + 1) * step + low - h + r.normal(0, .04) * H), int(x)
            if yy < 0 or xx + wd >= page.shape[1] or yy + h > page.shape[0]: continue
            np.maximum(page[yy:yy + h, xx:xx + wd], im, out=page[yy:yy + h, xx:xx + wd]); x += wd + r.normal(gap, .1) * H; right = max(right, x)
    page = page[:, :int(min(page.shape[1], right + 2 * H))]; return np.clip(paper_of(w, page.shape, r) * (1 - .97 * page), 0, 255).astype(np.uint8)


def long_page(w, r):
    f = [q for q in files(w) if "pLND" in q.name or "pWOZ" in q.name]; return cv2.imread(str(f[int(r.integers(len(f)))]), 0)


def text_rows(g):
    """Cuts a page between its rows of writing: [(top, bottom)]"""
    e = L.even_ink(g)
    if e is None: return []
    b = (L.binarize(e) < 128).sum(1).astype(float); k = max(9, len(b) // 150); b = np.convolve(b, np.ones(k) / k, "same"); on = b > .25 * np.percentile(b[b > 0], 60) if (b > 0).any() else b > 0; edge = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0])); return [(a, z) for a, z in zip(edge[::2], edge[1::2]) if z - a > .012 * len(b)]


def hard(w, kind):
    r = np.random.default_rng(seed("hard", w, kind)); font = PRINT[int(r.integers(len(PRINT)))]
    if kind == "letter drill":
        b = bank(w); c = sorted((k for k in b if k != "size" and len(b[k]) >= 6), key=lambda k: -len(b[k]))[:9]
        if sum(min(len(b[k]), 24) for k in c) < 50: return None
        return set_rows(w, [[b[k][i] for i in r.permutation(min(len(b[k]), 24))] for k in c], b["size"], r, .35)
    if kind == "same word again":
        W = {}
        for f in files(w):
            g = cv2.imread(str(f), 0)
            for n, q in words_of(f).items():
                for x0, y0, x1, y1 in q: im = g[max(y0, 0):y1, max(x0, 0):x1]; W.setdefault(n, []).append((np.clip(1 - im / max(float(np.percentile(im, 90)), 1.), 0, 1).astype(np.float32) * (im < .93 * np.percentile(im, 90)), 0))
        W = {n: q for n, q in W.items() if len(q) >= 3}; H = bank(w)["size"]
        if sum(len(n) * len(q) for n, q in W.items()) < 50: return None
        return set_rows(w, [q[i:i + 8] for q in W.values() for i in range(0, len(q), 8)], H, r, 1.)
    if kind == "same text twice":
        f = [q for q in files(w) if "pLND" in q.name]
        if len(f) < 2: return None
        a, b = (cv2.imread(str(q), 0) for q in f[:2]); k = [t[len(t) // 2 - 1][1] if len(t := text_rows(g)) >= 4 else None for g in (a, b)]
        if None in k: return None
        a, b = a[:k[0] + 10], b[:k[1] + 10]; W_ = max(a.shape[1], b.shape[1]); return np.vstack([cv2.copyMakeBorder(x, 0, 0, 0, W_ - x.shape[1], cv2.BORDER_REPLICATE) for x in (a, b)])
    g = long_page(w, r)
    if kind == "heading and lines": return M.with_print(M.on_paper(g, "lined", seed("l", w)), font, "header", int(r.integers(36, 58)), seed("h", w) % 1000)
    if kind == "worksheet": return M.with_print(g, font, "worksheet", int(r.integers(36, 58)), seed("h", w) % 1000)
    if kind == "squared paper": return M.on_paper(g, "grey grid", seed("g", w))
    t = text_rows(g)
    if len(t) < 4: return None
    if kind == "form, short answer": n = int(r.integers(1, 3)); return M.with_print(g[max(t[0][0] - 30, 0):t[n - 1][1] + 30], font, ["header", "header and footer"][int(r.integers(2))], int(r.integers(36, 58)), seed("h", w) % 1000)
    half = g.shape[1] // 2; rows = [g[max(a - 12, 0):z + 12, x:x + half] for a, z in t for x in (0, half)]; wid = half + 160; out = []
    if kind == "list":
        for i, q in enumerate(rows[:14]): p = np.full((q.shape[0] + 24, wid), 255, np.uint8); p[12:-12, 160:160 + q.shape[1]] = q; cv2.circle(p, (90 + int(r.integers(-3, 4)), p.shape[0] // 2 + int(r.integers(-4, 5))), int(r.integers(7, 11)), int(r.integers(40, 90)), -1, cv2.LINE_AA); out.append(p)
        return np.vstack(out)
    if kind == "table":
        rows = rows[:2 * (len(rows) // 2)]
        for i in range(0, len(rows), 2): h = max(x.shape[0] for x in rows[i:i + 2]) + 40; p = np.full((h, 2 * half + 120), 255, np.uint8); p[20:20 + rows[i].shape[0], 30:30 + half] = rows[i]; p[20:20 + rows[i + 1].shape[0], 80 + half:80 + 2 * half] = rows[i + 1]; cv2.line(p, (10, 2), (p.shape[1] - 10, 2), 70, 4); [cv2.line(p, (x, 0), (x, h), 70, 4) for x in (12, 55 + half, p.shape[1] - 12)]; out.append(p)
        return cv2.copyMakeBorder(np.vstack(out), 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
    raise ValueError(kind)


# ---------------------------------------------------------------- captures, the same for honest and pasted pages

def jpeg(g, q): return cv2.imdecode(cv2.imencode(".jpg", g, [1, q])[1], 0)


def fit(g, side): s = side / max(g.shape); return cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g


def capture(g, kind, sd):
    """blur b: sigma in pixels of a picture 1,024 pixels long."""
    r = np.random.default_rng(seed("capture", kind, sd))
    if kind == "as is": return g
    if kind == "scan noise": return np.clip(cv2.GaussianBlur(g, (0, 0), .9) + r.normal(0, 6, g.shape), 0, 255).astype(np.uint8)
    if kind.startswith("blur"): return cv2.GaussianBlur(g, (0, 0), float(kind[5:]) * max(g.shape) / 1024)
    if kind == "half size": return jpeg(cv2.resize(g, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), 70)
    if kind == "small": return jpeg(fit(g, 1000), 85)
    if kind == "chat twice": return jpeg(fit(jpeg(fit(g, 1600), 75), 1280), 70)
    if kind.startswith("photo"):
        if kind == "photo 3": return cv2.cvtColor(__import__("v18_warning_check").photo(g, 1 + sd % 2, sd % 1000), cv2.COLOR_BGR2GRAY)        # the older, softer photo
        from v18_photo import photo; return photo(g, r)
    if kind == "faded": return np.clip(255 - (255. - g) * .5 + r.normal(0, 3, g.shape), 0, 255).astype(np.uint8)
    if kind == "pencil": from v18_pencil import pencil; return pencil(g, .6, r)
    raise ValueError(kind)


# ---------------------------------------------------------------- measuring

def page(spec):
    """("real", person, file) or ("paste", person, examples, change, lines, which text, joined)"""
    if spec[0] == "real": return cv2.imread(str(ROOT / "data" / spec[2]), 0)
    if spec[0] == "paste": return pasted(spec[1], *spec[2:])
    if spec[0] == "hard": return hard(spec[1], spec[2])
    raise ValueError(spec)


def work(j):
    """(page, capture) -> [new value, old number of V18 (closest quarter) or None, marks, seconds], or None when the page cannot be made"""
    cv2.setNumThreads(1); import v19_letters as X
    g = page(j[0])
    if g is None: return j, None
    g = capture(g, j[1], seed(*j[0][:3])); t = time.time(); f, n = X.numbers(g); t = time.time() - t; old = None if j[0][1] in BUILD else L.page_numbers(g); return j, [f, n, round(t, 2), old and old["closest_quarter"]]


def run(jobs, name, say=200):
    """Measures what is not in outputs/v19/NAME.json yet; the raw numbers stay on this machine."""
    f = ROOT / f"outputs/v19/{name}.json"; f.parent.mkdir(parents=True, exist_ok=True); R = {(tuple(a), c): v for a, c, v in json.loads(f.read_text())} if f.exists() else {}; todo = [j for j in jobs if j not in R]; t = time.time()
    save = lambda: f.write_text(json.dumps([[*j, v] for j, v in R.items()]))  # noqa: E731
    with ProcessPoolExecutor(CORES, mp_context=multiprocessing.get_context("spawn")) as ex:
        for n, (j, v) in enumerate(ex.map(work, todo, chunksize=4), 1):
            R[j] = v
            if n % say == 0: save(); print(name, n, "of", len(todo), round(time.time() - t), "s", flush=True)
    save(); return R


def real_pages(part, caps): return [(("real", w, f"{f.parent.name}/{f.name}"), c) for w in people(part) for f in files(w) for c in caps]


def rich_people(part, most=None):
    with ProcessPoolExecutor(CORES, mp_context=multiprocessing.get_context("spawn")) as ex: ok = [w for w, b in zip(people(part), ex.map(bank, people(part))) if rich(b)]
    r = np.random.default_rng(seed("rich", part)); return sorted(ok[i] for i in r.permutation(len(ok))[:most])


SMALL = ["as is", "photo 1", "blur 1"]


def fit_weights():
    """Part 1. Weights and limit from build and limit people. The value: 0 is the middle honest page, 1 is one standard deviation."""
    import v19_letters as X
    rich_ = rich_people("build", 80); r = np.random.default_rng(1); P = [(("paste", w, k, ch, n, 0, False), SMALL[r.integers(3)]) for w in rich_ for k in (1, 3, 10) for ch in ("moved", "bend 4") for n in (8, 15)]
    R = run(P + real_pages("build", SMALL) + real_pages("limit", SMALL), "fit1")
    K = [k for k in R if R[k] and R[k][0] and R[k][1] >= X.LEAST]; F = np.array([R[k][0] for k in K]); h = np.array([k[0][0] == "real" for k in K]); m, s = F[h].mean(0), F[h].std(0); c = np.array([-.5, -.5, -.4])               # a plain sum: a fitted one leaned on one number only
    z = (F - m) / s @ c; X.MEAN, X.SPREAD, X.WEIGHT, X.BIAS = m.round(4).tolist(), s.round(4).tolist(), (c / z[h].std()).round(4).tolist(), round(float(-np.median(z[h]) / z[h].std()), 4); v = {k: X.score(R[k][0]) for k in K}; H = sorted((x, k) for k, x in v.items() if k[0][0] == "real")
    top, mid = H[-1][0], float(np.median([x for x, _ in H])); print("MEAN, SPREAD, WEIGHT, BIAS =", X.MEAN, X.SPREAD, X.WEIGHT, X.BIAS); print("highest honest", [(round(x, 2), *k[0][1:], k[1]) for x, k in H[-12:]], "median", round(mid, 2)); print("LIMIT =", round(top + .1 * (top - mid), 2))
    for g in sorted({k[0][2:4] for k in v if k[0][0] == "paste"}): q = [x for k, x in v.items() if k[0][0] == "paste" and k[0][2:4] == g]; print(g, len(q), "over the limit", round(float(np.mean([x >= top + .1 * (top - mid) for x in q])), 3))


def table(R, old_limit=.10):
    """Counts for people and pages, and the same for the old number of V18."""
    import v19_letters as X
    out = {"limit": X.LIMIT, "honest": {}, "pasted": {}}; val = {k: None if not v or v[0] is None else X.score(v[0]) for k, v in R.items()}
    for c in sorted({k[1] for k in R}):
        q = [k for k in R if k[1] == c and k[0][0] == "real"]; hit = lambda f: sorted({k[0][1] for k in q if f(k)})  # noqa: E731
        out["honest"][c] = {"people": len({k[0][1] for k in q}), "pages": len(q), "answered": sum(val[k] is not None for k in q), "people answered": len(hit(lambda k: val[k] is not None)), "people flagged": len(hit(lambda k: val[k] is not None and val[k] >= X.LIMIT)), "pages flagged": sum(val[k] is not None and val[k] >= X.LIMIT for k in q), "highest": round(max([val[k] for k in q if val[k] is not None], default=0), 2), "old people flagged": len(hit(lambda k: R[k][3] is not None and R[k][3] < old_limit)), "old answered": sum(R[k][3] is not None for k in q)}
    for g in sorted({(k[0][2:5] + k[0][6:], k[1]) for k in R if k[0][0] == "paste"}):
        q = [k for k in R if k[0][0] == "paste" and (k[0][2:5] + k[0][6:], k[1]) == g and R[k]]; n = " | ".join(map(str, (*g[0][:3], "joined" if g[0][3] else "separate", g[1]))); out["pasted"][n] = {"pages": len(q), "answered": sum(val[k] is not None for k in q), "caught": sum(val[k] is not None and val[k] >= X.LIMIT for k in q), "old caught": sum(R[k][3] is not None and R[k][3] < old_limit for k in q)}
    return out


def first():
    """Part 1 of the plan: 30 people, once."""
    f = ROOT / "results/v19_letters_first.json"
    if f.exists(): raise SystemExit("part 1 has been judged already")
    ws = rich_people("small judging"); R = run(real_pages("small judging", SMALL) + [(("paste", w, k, ch, n, 0, False), c) for w in ws for k in (1, 3, 10) for ch in ("exact", "bend 4") for n in (8, 15) for c in SMALL], "first")
    t = table(R); share = lambda a, k=None: (lambda q: round(sum(v["caught"] for v in q) / sum(v["pages"] for v in q), 3))([v for n, v in t["pasted"].items() if n.split(" | ")[1] == a and (k is None or n.split(" | ")[0] == str(k))])  # noqa: E731
    t["people"] = 30; t["people with letters that can be cut"] = len(ws); t["caught"] = {a: {k: share(a, k) for k in (1, 3, 10)} for a in ("exact", "bend 4")}; c = t["caught"]
    t["rule"] = {"1 nobody flagged": all(v["people flagged"] == 0 for v in t["honest"].values()), "2 exact at least 95%, each": min(c["exact"].values()) >= .95, "3 bend 4 at least 80, 80, 60%": c["bend 4"][1] >= .8 and c["bend 4"][3] >= .8 and c["bend 4"][10] >= .6}
    t["seconds a page"] = {"median": float(np.median([v[2] for v in R.values() if v])), "slowest": max(v[2] for v in R.values() if v)}; f.write_text(json.dumps(t, indent=1) + "\n"); show(t)


def show(t):
    print("limit", t["limit"]); print(f"{'honest pages':16s}" + "".join(f"{k:>18s}" for k in next(iter(t["honest"].values()))))
    for c, v in t["honest"].items(): print(f"{c:16s}" + "".join(f"{x:>18}" for x in v.values()))
    print(f"{'pasted: examples | change | lines | joins | capture':58s}   pages answered caught old")
    for c, v in t["pasted"].items(): print(f"{c:58s}" + "".join(f"{x:>8}" for x in v.values()))
    for k in ("people", "people with letters that can be cut", "caught", "rule", "seconds a page"): print(k, t.get(k))


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "split": WRITERS.write_text(json.dumps({"seed": "v19-letters", "split": split()}) + "\n"); print({k: len(v) for k, v in split().items()})
    elif a == "fit": fit_weights()
    elif a == "first": first()
    elif a == "report": [(print(f"\n=== {f.name}"), show(json.loads(f.read_text()))) for f in (ROOT / "results/v19_letters_first.json", ROOT / "results/v19_letters.json") if f.exists()]
