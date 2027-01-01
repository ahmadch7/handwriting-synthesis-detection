"""Worksheets: print and handwriting on one page. V9 gives printed lines 0.00, and a page is the mean of its lines: print hides the handwriting.   Rules: docs/v18_worksheet_plan.md

    from v18_worksheet import handwritten
    lines, facts = handwritten(gray)        the lines of page_lines() without the printed ones. With fewer than two surely printed lines: exactly page_lines(gray)
The formula (build people and build fonts): scripts/v18_worksheet_fit.py      -> results/v18_worksheet_fit.json
python scripts/v18_worksheet.py judge       -> results/v18_worksheet.json

What tells print: letters stand on one exact line, are of two or three exact heights, have upright strokes of even width, and stand close."""
import json, multiprocessing, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
from hwsd.preprocess import pipeline as L  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent; FIT, OUT, DIR = ROOT / "results/v18_worksheet_fit.json", ROOT / "results/v18_worksheet.json", Path("outputs/v18/worksheet")


def features(l):
    """Eleven numbers of one line as page_lines() gives it, or None with fewer than 5 letters."""
    ink = (l < 153).astype(np.uint8); st = cv2.connectedComponentsWithStats(ink, connectivity=8)[2][1:]; s = st[st[:, 4] >= 6]
    if len(s) < 5: return None
    H = np.percentile(s[:, 3], 85); k = s[(s[:, 3] > .35 * H) & (s[:, 2] < 4 * H) & (s[:, 3] < 1.8 * H)]
    if len(k) < 5: return None
    x = k[:, 0] + k[:, 2] / 2; i = np.argsort(x); x, b, t, h = x[i], (k[:, 1] + k[:, 3])[i].astype(float), k[:, 1][i].astype(float), k[:, 3][i].astype(float); m = len(i) // 2
    slope = np.median((b[m:] - b[:len(i) - m]) / np.maximum(x[m:] - x[:len(i) - m], 1)); b, t = b - slope * x, t - slope * x; tol = max(.05 * H, .8)
    near = lambda v: max(float(np.mean(abs(v - c) <= tol)) for c in v); pair = lambda q: float(np.mean([min(abs(q[j] - q[j + 1:j + 4])) <= max(.035 * H, .6) for j in range(len(q) - 1)]))
    d = cv2.distanceTransform(ink, cv2.DIST_L2, 3); r = d[(d > 0) & (d >= cv2.dilate(d, np.ones((3, 3))) - 1e-4)]; g = cv2.GaussianBlur(l, (0, 0), .8).astype(np.float32); gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1); q = np.hypot(gx, gy); a = np.degrees(np.arctan2(gy, gx)) % 180; e = q > .25 * q.max(); part = lambda w: float(q[e & w].sum() / q[e].sum())
    return [pair(b), pair(t), pair(h), near(b), near(t), near(h), float(np.percentile(r, 75) - np.percentile(r, 25)) / max(float(np.median(r)), .5), part((a < 6) | (a > 174)), part(abs(a - 90) < 6), float(H) / l.shape[0], len(k) * H / l.shape[1]]


def design(X, f=None):
    A = np.hstack([X, X ** 2]); m, s = (A.mean(0), A.std(0) + 1e-9) if f is None else (np.array(f["mean"]), np.array(f["sd"])); return np.hstack([(A - m) / s, np.ones((len(A), 1))]), m, s


def solve(X, y, l=1e-2):
    B, m, s = design(X); w = np.zeros(B.shape[1]); c = np.where(y, .5 / y.mean(), .5 / (1 - y.mean())); keep = np.r_[np.ones(len(w) - 1), 1e-6]
    for _ in range(40): p = 1 / (1 + np.exp(-B @ w)); w -= np.linalg.solve((B * (c * p * (1 - p))[:, None]).T @ B + l * len(y) * np.diag(keep), B.T @ (c * (p - y)) + l * len(y) * np.r_[w[:-1], 0])
    return {"weights": w.tolist(), "mean": m.tolist(), "sd": s.tolist()}


def printed(lines, fit=None):
    """For each line: is it print? Fewer than two sure ones on a page: none. Then also unsure ones of the same letter size."""
    f = fit or json.loads(FIT.read_text()); F = [features(l) for l in lines]; s = np.array([-99. if x is None else (design(np.array([x]), f)[0] @ np.array(f["weights"]))[0] for x in F]); sure = s > f["sure"]
    if sure.sum() < 2: return np.zeros(len(lines), bool)
    size = np.array([0. if x is None else x[9] * l.shape[0] for x, l in zip(F, lines)]); mid = np.median(size[sure]); return sure | ((s > f["maybe"]) & (abs(size / mid - 1) < .25))


def handwritten(gray, fit=None, pale=True):
    """(lines, {"printed": how many were left out, "again": looked a second time, "at": where the lines lie, "only print": nothing else was found})

    "only print" is a typed page, OR ONE OF PASTED LETTERS: these stand as exactly as print. Never tell a user "no handwriting" from it alone; ask scripts/v18_print.py."""
    where = {}; found, angle = L._grey_lines(gray, drop_slivers=True, where=where); lines = [l for l in found if l.shape[1] >= 96]
    out = printed(lines, fit)
    at = lambda ls, w: [w.get(id(l), (0, 0, 0, 0))[:4] for l in ls]
    if not out.any(): w = {}; a = L.page_lines(gray, pale=pale, where=w); return a, {"printed": 0, "again": False, "at": at(a, w)}
    keep = [l for l, o in zip(lines, out) if not o]
    if len(keep) >= L.MIN_LINES: return keep, {"printed": int(out.sum()), "again": False, "at": at(keep, where)}
    h, w = gray.shape; g = cv2.warpAffine(gray, cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) if abs(angle) >= .3 else gray.copy()          # print painted as paper: now pencil is the darkest thing on the page
    paper = cv2.medianBlur(cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((k := max(31, min(g.shape) // 40 | 1), k), np.uint8)), 21)
    for l, o in zip(lines, out):
        if o: x, y, a, b = (int(v) for v in where[id(l)][:4]); c = (slice(max(0, y - 2), y + b + 2), slice(max(0, x - 6), x + a + 6)); g[c] = paper[c]
    w2 = {}; again = L.page_lines(g, pale=pale, where=w2); again = [l for l, o in zip(again, printed(again, fit)) if not o]; more = len(again) > len(keep); return (again if more else keep), {"printed": int(out.sum()), "again": True, "only print": not (again or keep), "at": at(again, w2) if more else at(keep, where)}


# ---- worksheets made by program: real handwriting, printed text around it
TEXT = ["1. Read the text and answer the questions below.", "2. Explain in your own words what the author means.", "3. Calculate the area of the triangle. Show your work.", "Name:            Class:            Date:", "4. Describe two differences between the pictures.", "Write at least five sentences.", "5. Why does the ice melt faster in salt water?", "Use the words in the box: heat, cold, energy, water.", "6. Solve for x and check your answer.", "Points: ____ / 20", "7. Give one example from daily life.",
        "Part B: Short answers (10 points)", "Turn the page when you have finished.", "8. Complete the table with the missing numbers.", "Remember to write clearly and to use full sentences.", "9. What would happen if there were no gravity?", "The river rises in the mountains and flows into the sea.", "Many towns were built on its banks a long time ago.", "People used the water for drinking, washing and trade.", "10. Underline the verbs in the sentences above."]
LAYOUTS = ("header", "questions", "passage", "label"); BUILD_FONTS = ("DejaVuSans.ttf", "DejaVuSerif.ttf", "LiberationSans-Regular.ttf", "LiberationSerif-Regular.ttf", "LiberationSans-Bold.ttf", "LiberationSerif-Italic.ttf"); NEW_FONTS = ("Carlito-Regular.ttf", "Caladea-Regular.ttf", "FreeSerif.ttf", "Inter-Regular.otf")


def font(name): return next(str(f) for r in ("/usr/share/fonts", "/usr/local/share/fonts") for f in Path(r).rglob(name))


def block(ttf, rows, size, width, ink, paper):
    from PIL import Image, ImageDraw, ImageFont
    f = ImageFont.truetype(font(ttf), size); im = Image.new("L", (width, int(size * 1.5 * len(rows)) + size), paper); d = ImageDraw.Draw(im)
    for i, t in enumerate(rows): d.text((int(.06 * width), size // 2 + int(i * size * 1.5)), t, ink, font=f)
    return cv2.GaussianBlur(np.array(im), (0, 0), .6)


def sheet(g, layout, ttf, r):
    """A page of handwriting (about 2,000 pixels high) with print of 9 to 15 points: (page, rows where print stands)"""
    w = g.shape[1]; size = int(r.integers(22, 38)); ink, paper = int(r.integers(10, 70)), int(np.percentile(g, 75)); pick = lambda n: [TEXT[i] for i in r.permutation(len(TEXT))[:n]]; make = lambda n: block(ttf, pick(n), size, w, ink, paper)
    low = (g < .8 * paper).sum(1).astype(float); rows = np.where(low > 2)[0]; a, b = (rows[0], rows[-1]) if len(rows) else (0, len(g))
    if layout == "header": parts = [(make(int(r.integers(3, 7))), True), (g, False)]
    elif layout == "passage": parts = [(make(int(r.integers(11, 17))), True), (g, False)]
    elif layout == "label":
        lab = block(ttf, ["Answer:", "(use the", "back page", "if needed)", "Points:", "Teacher:"], size, 360, ink, paper); left = np.full((len(g), 360), paper, np.uint8); k = min(len(left) - a, len(lab)); left[a:a + k] = lab[:k]; return np.hstack([left, g]), []
    else:
        smooth = np.convolve(low, np.ones(9) / 9, "same"); n = 4; cuts = [a + int((b - a) * (i + .5) / n) for i in range(1, n)]; reach = max(int((b - a) / n / 3), 5); cuts = [c - reach + int(np.argmin(smooth[c - reach:c + reach])) for c in cuts]; parts, last = [], 0
        for c in [max(a - 12, 1), *cuts]: parts += [(g[last:c], False), (make(1), True)]; last = c
        parts.append((g[last:], False))
    at, where = 0, []
    for p, is_print in parts:
        if is_print: where.append((at, at + len(p)))
        at += len(p)
    return np.vstack([p for p, _ in parts]), where


# ---- the judging
T0 = 0.6733651922293105
def start(): import v18_pencil as P; P.start(); globals()["V9"] = P.D.page_model()[0]
def score(ls): return float(np.mean([V9.score_line(l).score for l in ls])) if len(ls) >= 4 else None


def real(p):
    """One real form: lines today and lines left, each in the written and in the printed part."""
    import v18_pencil as P
    g = cv2.imread(str(p["file"]), 0); t = p["file"].with_suffix(".xml").read_text(encoding="utf-8"); y0 = min(int(float(v)) for b in re.findall(r"<TextLine\b.*?</TextLine>", t, re.S) for q in re.findall(r'<Polygon POINTS="([^"]+)"', b)[:1] for v in q.split()[1::2]) - 10; w = {}; a = L.page_lines(g, where=w); b, f = handwritten(g); part = lambda boxes: [sum(y + h / 2 >= y0 for _, y, _, h in boxes), sum(y + h / 2 < y0 for _, y, _, h in boxes)]
    return {"person": p["person"], "pencil": p["pencil"], "marked": len(re.findall(r"<TextLine\b", t)), "today": part([w[id(l)][:4] for l in a if id(l) in w]), "left": part(f["at"]), "score today": score(a), "score left": score(b)}


def person(w):
    """One person: pages without print, and worksheets with the new fonts."""
    import v18_blur_trial as T
    from v18_pencil import pencil
    from v18_photo import photo
    f = DIR / f"{w}.json"
    if f.exists(): return json.loads(f.read_text())
    g = cv2.imread(f"data/csafe_new/{w}_s01_pWOZ_r02.png", 0); k = 2000 / max(g.shape); g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else g; seed = lambda *a: np.random.default_rng(T.seed(w, "sheet", *a)); ttf = NEW_FONTS[T.seed(w, "font") % 4]; out = {"font": ttf}
    for form in ("scan", "photo"):
        x = photo(g, seed("plain photo")) if form == "photo" else g; out[f"{form}: no print"] = {"lines": len(L.page_lines(x, pale=True)), "left out": handwritten(x)[1]["printed"]}
        for l in (*LAYOUTS, "pencil, header"):
            y, rows = sheet(pencil(g, .75, seed("pencil")) if l[:3] == "pen" else g, "header" if l[:3] == "pen" else l, ttf, seed(l)); y = photo(y, seed(form, l)) if form == "photo" else y; a = L.page_lines(y); b, q = handwritten(y); r = {"today": len(a), "left": len(b), "left out": q["printed"]}
            if form == "scan" and l != "label": r["print among them"] = sum(any(u <= m + h / 2 <= v for u, v in rows) for _, m, _, h in q["at"])
            if l == "passage": r |= {"score today": score(a), "score": score(b)}
            out[f"{form}: {l}"] = r
    f.write_text(json.dumps(out)); return out


def neat(w):
    g = cv2.imread(f"data/csafe/{w}_s01_pLND_r01.png", 0); n = len(L._grey_lines(g, drop_slivers=True)[0]); return [n, handwritten(g)[1]["printed"]]


def artificial(a):
    """Pasted letters and decoder copies of the blur trial: does the print filter eat them?"""
    w, k = a; g = cv2.imread(f"outputs/v18/blur_trial/pages/{w}_{k}.png", 0)
    if g is None: return None
    b, f = handwritten(g); n = len(L.page_lines(g, pale=True)); return [k, n, f["printed"], len(b), bool(f.get("only print"))]


def judge(raters=()):
    import pypdfium2 as pdfium
    import v18_blur_trial as T
    import v18_pencil as P
    assert not OUT.exists(), "judged already"
    DIR.mkdir(parents=True, exist_ok=True); pages, who = P.cremma(); R2 = [json.loads(Path(f).read_text()) for f in raters]; key = json.loads(Path("outputs/v18/accused/key.json").read_text()) if R2 else {}; built = set(T.people()["train"]); N = sorted(w for n, w in (key.items() if isinstance(key, dict) else enumerate(key, 1)) if all(w_neat(r, n) for r in R2) and w not in built) if R2 else []
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn"), initializer=start) as ex: F = list(ex.map(real, [p for p in pages if p["person"] in who["judge"]])); E = list(ex.map(neat, N)); C = [c for c in ex.map(artificial, [(w, k) for w in T.people()["test"][:100] for k in ("pasted", "copy")]) if c]; Q = list(ex.map(person, T.people()["test"]))
    res = {}; left = [sum(x["left"][i] for x in F) for i in (0, 1)]; hand = sum(x["today"][0] for x in F)
    res["real forms"] = {"pages, people": [len(F), len({x["person"] for x in F})], "lines today: hand, print": [hand, sum(x["today"][1] for x in F)], "lines left: hand, print": left, "pages with 4 handwritten lines marked: with 4 lines left, of": [sum(sum(x["left"]) >= 4 for x in F if x["marked"] >= 4), sum(x["marked"] >= 4 for x in F)], "pages that lose an answer": sum(x["score today"] is not None and x["score left"] is None for x in F), "of these with 4 marked lines": sum(x["score today"] is not None and x["score left"] is None and x["marked"] >= 4 for x in F), "flagged today, repaired": [sum((x[k] or 0) >= T0 for x in F) for k in ("score today", "score left")], "highest score repaired": max(x["score left"] or 0 for x in F)}
    for form in ("scan", "photo"):
        v = [q[f"{form}: no print"] for q in Q]; res[f"{form}, no print: pages changed, lines left out, of"] = [sum(x["left out"] > 0 for x in v), sum(x["left out"] for x in v), len(v)]
        for l in (*LAYOUTS, "pencil, header"):
            v = [(q[f"{form}: no print"]["lines"], q[f"{form}: {l}"]) for q in Q]; ok = [(n, x) for n, x in v if n >= 4]; r = {"lines: no print, with print today, left": [sum(n for n, _ in v), sum(x["today"] for _, x in v), sum(x["left"] for _, x in v)], "right number (20%): today, repaired, of": [sum(abs(x["today"] - n) <= .2 * n for n, x in ok), sum(abs(x["left"] - n) <= .2 * n for n, x in ok), len(ok)], "pages where print was left out": sum(x["left out"] > 0 for _, x in v), "4 lines or more left, of": [sum(x["left"] >= 4 for _, x in ok), len(ok)]}
            if "print among them" in v[0][1]: r["print among the lines left"] = [sum(x["print among them"] for _, x in v), sum(x["left"] for _, x in v)]
            if l == "passage": r["flagged today, repaired, of"] = [sum((x["score today"] or 0) >= T0 for _, x in v), sum((x["score"] or 0) >= T0 for _, x in v), sum(x["score"] is not None for _, x in v)]; r["highest repaired"] = max(x["score"] or 0 for _, x in v)
            res[f"{form}: {l}"] = r
    res["very neat people who did not build: people, lines, left out, pages changed"] = [len(E), sum(e[0] for e in E), sum(e[1] for e in E), sum(e[1] > 0 for e in E)]
    res["artificial pages: pages, with lines left out, lines, lines left out, pages with 4 lines today, of these under 4 left"] = {k: [sum(c[0] == k for c in C), sum(c[0] == k and c[2] > 0 for c in C), sum(c[1] for c in C if c[0] == k), sum(c[2] for c in C if c[0] == k), sum(c[0] == k and c[1] >= 4 for c in C), sum(c[0] == k and c[1] >= 4 and c[3] < 4 for c in C)] for k in ("pasted", "copy")}
    start(); g = pdfium.PdfDocument(str(ROOT / "demo/samples/ai-handwriting-page.pdf"))[0].render(scale=200 / 72).to_numpy(); g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY) if g.ndim == 3 else g; A = {}
    for t in NEW_FONTS:
        for l in ("passage", "header", "questions", "label"): y = sheet(g, l, t, np.random.default_rng(T.seed("ai", t, l)))[0]; A[f"{l}, {t.split('-')[0].split('.')[0]}"] = [score(L.page_lines(y)), score(handwritten(y)[0])]
    res["the AI page with print: score today, repaired"] = A
    sc = ("header", "questions", "passage"); f = res["real forms"]; res["rules"] = {"1": left[1] <= .05 * sum(left) and left[0] >= .9 * hand, **{f"2 {l}": res[f"scan: {l}"]["print among the lines left"][0] <= .1 * res[f"scan: {l}"]["print among the lines left"][1] for l in sc}, **{f"3 {k}": res[f"{k}, no print: pages changed, lines left out, of"][0] <= .01 * len(Q) for k in ("scan", "photo")}, "4": f["flagged today, repaired"][1] <= .01 * len(F) and all(res[f"{k}: passage"]["flagged today, repaired, of"][1] <= .01 * len(Q) for k in ("scan", "photo")), **{f"6 {k}": v[5] <= .05 * v[4] for k, v in res["artificial pages: pages, with lines left out, lines, lines left out, pages with 4 lines today, of these under 4 left"].items()}, "5": all((b or 0) >= T0 for n, (a, b) in A.items() if n.startswith("passage"))}
    OUT.write_text(json.dumps(res, indent=1) + "\n"); print(json.dumps(res, indent=1))


def w_neat(r, n):
    """Did this rater call strip n very neat?"""
    v = r.get(str(n), {}); return bool(v.get("neat")) if isinstance(v, dict) else "neat" in v


if __name__ == "__main__":
    judge(sys.argv[2:]) if sys.argv[1] == "judge" else print(__doc__)
