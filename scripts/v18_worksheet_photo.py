"""Task 42 (39): the worksheet filter on photos. Before a line is measured it is enlarged and laid straight; then it is judged together with its neighbours.   Rules: docs/v18_worksheet_photo_plan.md

    from v18_worksheet_photo import handwritten          as in v18_worksheet.py, with this second look
python scripts/v18_worksheet_photo.py build | judge      -> results/v18_worksheet_photo_fit.json, results/v18_worksheet_photo.json

Why the first filter fails on photos: it takes one straight line under the letters, and curled paper bends print; and blur glues small letters together, so that there is nothing left to count."""
import json, sys
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
import v18_worksheet as W  # noqa: E402

FIT, OUT, DIR, L = W.ROOT / "results/v18_worksheet_photo_fit.json", W.ROOT / "results/v18_worksheet_photo.json", Path("outputs/v18/worksheet_photo"), W.L
OPEN, DROP, RIDGE = 2., 1.25, 3e-4          # two lines over OPEN: there is print on this page. Then every line over DROP, seen with its neighbours, goes. Chosen on build people
JUDGE_FONTS = ("FreeSans.ttf", "Loma.otf", "LiberationMono-Regular.ttf", "DejaVuSansMono.ttf"); LAYOUTS = ("passage", "header", "questions", None); SHEETS = ("passage", "header", "questions")


def straight(l, size=36.):
    """(the line enlarged to letters 36 pixels high and laid on a straight baseline, letter height), or None with fewer than 5 letters."""
    s = cv2.connectedComponentsWithStats((l < 153).astype(np.uint8), connectivity=8)[2][1:]; s = s[s[:, 4] >= 6]
    if len(s) < 5: return None
    H = np.percentile(s[:, 3], 85); k = s[(s[:, 3] > .35 * H) & (s[:, 3] < 1.8 * H)]
    if len(k) < 5: return None
    z = float(np.clip(size / H, 1, 4)); x = k[:, 0] + k[:, 2] / 2; i = np.argsort(x); x = x[i]; b = (k[:, 1] + k[:, 3])[i].astype(float); c0, c1 = x.mean(), max(x.std(), 1); u = (x - c0) / c1; w = np.ones(len(x))
    for _ in range(15): c = np.polyfit(u, b, 3 if len(x) >= 15 else 1, w=np.sqrt(w)); w = 1 / np.maximum(abs(b - np.polyval(c, u)), .02 * H)          # the curve most letters stand on; g, p and y do not pull
    X = np.arange(l.shape[1]); y = np.polyval(c, np.clip((X - c0) / c1, u[0], u[-1])); y = y - np.median(y); pad = int(H); h, wd = l.shape; my, mx = np.mgrid[0:int((h + 2 * pad) * z), 0:int(wd * z)].astype(np.float32); mx /= z; my = my / z - pad; my += np.interp(mx[0], X, y).astype(np.float32)[None]
    return cv2.remap(l, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=255), H * z


def profile(l, H):
    """Seven numbers that need no single letters: how sharply the ink of a straight line ends at the baseline and at the top of the small letters, and how steady both are along it."""
    d = 255. - l.astype(float); d[d < 40] = 0; out = []
    for c in np.array_split(d, max(3, int(d.shape[1] // (8 * H))), axis=1):
        p = c.sum(1)
        if p.max() <= 0: continue
        e = max(1, int(round(.1 * H))); down, up = (p[:-e] - p[e:]) / p.max(), (p[e:] - p[:-e]) / p.max(); i = int(np.argmax(down)); j = int(np.argmax(up[:max(i, 1)])); out.append([down[i], up[j], (i - j) / H, p[j + e:i + 1].sum() / p.sum() if i + 1 > j + e else 0., i])
    if len(out) < 2: return None
    a = np.array(out); return [*np.median(a[:, :4], 0).tolist(), float(a[:, 4].std() / H), float(a[:, 2].std()), float(a[:, 0].std())]


def measures(l):
    """The eleven numbers of v18_worksheet.py for the line as it is and laid straight, and its profile: 29 numbers, or None; and the letter size."""
    a = W.features(l); q = None if a is None else straight(l); b = None if q is None else W.features(q[0]); c = None if b is None else profile(*q); return (None, 1.) if c is None else ([*a, *b, *c], float(a[9] * l.shape[0]))


def solve(X, y, l):
    """The same formula as W.solve(), with steps that are halved until they help: with so many numbers the plain steps can run away (they did, once, on build people)."""
    B, m, s = W.design(X); k = B.shape[1]; w = np.zeros(k); c = np.where(y, .5 / y.mean(), .5 / (1 - y.mean())); keep = l * len(y) * np.r_[np.ones(k - 1), 1e-6]; cost = lambda w: float((c * (np.logaddexp(0, B @ w) - y * (B @ w))).sum() + .5 * (keep * w * w).sum()); now = cost(w)
    for _ in range(100):
        p = 1 / (1 + np.exp(-np.clip(B @ w, -40, 40))); d = np.linalg.solve((B * (c * p * (1 - p))[:, None]).T @ B + np.diag(keep), B.T @ (c * (p - y)) + keep * w); t = 1.
        while (new := cost(w - t * d)) > now and t > 1e-6: t /= 2
        if now - new < 1e-7 * now: break
        w, now = w - t * d, new
    return {"weights": w.tolist(), "mean": m.tolist(), "sd": s.tolist()}


def value(X, f): return W.design(np.array(X), f)[0] @ np.array(f["weights"])


def context(s, size):
    """Seven numbers for every line that has a score: itself, the line above and below, the page's highest, lowest and middle score, and its letters against the page's."""
    n = len(s); v = s[~np.isnan(s)]; near = lambda i, d: next((s[j] for j in range(i + d, n if d > 0 else -1, d) if not np.isnan(s[j])), s[i]); mid = np.nanmedian(size)
    return [None if np.isnan(s[i]) else [s[i], near(i, -1), near(i, 1), float(np.percentile(v, 90)), float(np.percentile(v, 10)), float(np.median(v)), float(np.log(size[i] / mid))] for i in range(n)]


def decide(s, t):
    """s: the score of every line alone, t: with its neighbours."""
    return (np.nan_to_num(t, nan=-99) > DROP) if (np.nan_to_num(s, nan=-99) > OPEN).sum() >= 2 else np.zeros(len(s), bool)


def printed(lines, fit=None):
    f = fit or json.loads(FIT.read_text())
    if len(lines) < 2: return np.zeros(len(lines), bool)
    M = [measures(l) for l in lines]; s = np.array([np.nan if m is None else value([m], f["alone"])[0] for m, _ in M])
    if np.isnan(s).all(): return np.zeros(len(lines), bool)
    return decide(s, np.array([np.nan if c is None else value([c], f["with neighbours"])[0] for c in context(s, np.array([z for _, z in M]))]))


def handwritten(gray, pale=True):
    """As v18_worksheet.handwritten(), and also for the lines of the look for pale ink: on one photo in five these are the only lines, and the first filter never saw them."""
    old = W.printed; W.printed = lambda lines, fit=None: printed(lines)
    try: b, f = W.handwritten(gray, pale=pale)
    finally: W.printed = old
    if f["printed"] or not (out := printed(b)).any(): return b, f
    keep = [i for i, o in enumerate(out) if not o]; return [b[i] for i in keep], f | {"printed": int(out.sum()), "at": [f["at"][i] for i in keep], "only print": not keep}


# ---- labelled pages: the same photo taken of two masks, one black where print stands and one black where the hand stands
def made(g, layout, ttf, form, rng):
    """(page, [mask of the hand, mask of the print]). rng("sheet") and rng("photo") give fresh random numbers, the same for the same name."""
    from v18_photo import photo
    y, rows = W.sheet(g, layout, ttf, rng("sheet")) if layout else (g, []); mark = np.zeros(len(y), bool)
    for a, b in rows: mark[a:b] = True
    low = y < .8 * np.percentile(y, 75); m = [cv2.erode(np.where(low & (mark if k else ~mark)[:, None], 0, 255).astype(np.uint8), np.ones((9, 9), np.uint8)) for k in (0, 1)]
    return (photo(y, rng("photo")), [photo(q, rng("photo")) for q in m]) if form == "photo" else (y, m)


def turned(m, angle):
    h, w = m.shape; return cv2.warpAffine(m, cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.), (w, h), borderValue=255) if abs(angle) >= .3 else m


def labels(boxes, m):
    """1 print, 0 hand, -1 neither (table, edge of the page, empty) for boxes in the turned page."""
    out = []
    for x, y, b, h in (tuple(int(v) for v in k[:4]) for k in boxes):
        q = [255. - cv2.GaussianBlur(k[y:y + h, x:x + b], (0, 0), 1) for k in m]; both = np.minimum(*q).mean(); hand, pr = (float(z.mean() - both) for z in q); out.append(-1 if max(hand, pr) < 6 else int(pr > hand))          # dark in both pictures: table or shadow
    return out


def first_look(y): w = {}; F, a = L._grey_lines(y, drop_slivers=True, where=w); F = [l for l in F if l.shape[1] >= 96]; return F, a, [w[id(l)] for l in F]


def looked_at(y):
    """(lines, angle, where they lie): all lines there are to judge, those of the look for pale ink where the first look finds fewer than 4."""
    F, a, at = first_look(y)
    if len(F) < L.MIN_LINES and (dark := L.darken_pale(y)) is not None:
        w = {}; t = L.page_lines(y, pale=True, where=w)
        if len(t) >= L.MIN_LINES: return t, L._grey_lines(dark, drop_slivers=True)[1], [w[id(l)] for l in t]
    return F, a, at


def small(w): g = cv2.imread(f"data/csafe/{w}_s01_pLND_r01.png", 0); k = 2000 / max(g.shape); return cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)


# ---- building: the 120 "train" people of the blur trial, the 7 form people who built the first filter, six build fonts
def measure(j):
    """One build person: every layout once as scan and twice as stand-in photo."""
    import v18_blur_trial as T
    cv2.setNumThreads(1); w, i = j; g = small(w); R = []; f = DIR / "build" / f"{w}.json"
    if f.exists(): return json.loads(f.read_text())
    for form, draw in (("photo", ()), ("photo", ("again",)), ("scan", ())):
        for l in LAYOUTS:
            y, m = made(g, l, W.BUILD_FONTS[i % 6], form, lambda *a: np.random.default_rng(T.seed(w, str(l), form, "build", *draw, *a))); F, a, at = looked_at(y); R.append([w, i % 6, l or "none", form, labels(at, [turned(q, a) for q in m]), [measures(x) for x in F]])
    f.write_text(json.dumps(R)); return R


def top(p):
    """Where the handwriting starts on a real form."""
    import re
    return min(int(float(v)) for b in re.findall(r"<TextLine\b.*?</TextLine>", p["file"].with_suffix(".xml").read_text(encoding="utf-8"), re.S) for q in re.findall(r'<Polygon POINTS="([^"]+)"', b)[:1] for v in q.split()[1::2]) - 10


def build():
    import v18_blur_trial as T
    import v18_pencil as P
    f = DIR / "build_measures.json"; (DIR / "build").mkdir(parents=True, exist_ok=True)
    if f.exists(): R = json.loads(f.read_text())
    else:
        R = [r for j in enumerate(T.people()["train"]) for r in measure(j[::-1])]; pages, who = P.cremma()
        for p in pages:
            if p["person"] in who["build"]: F, _, at = looked_at(cv2.imread(str(p["file"]), 0)); y0 = top(p); R.append([p["person"], who["build"].index(p["person"]) % 6, "form", "form", [int(b[1] + b[3] / 2 < y0) for b in at], [measures(x) for x in F]])
        f.write_text(json.dumps(R))
    lot = np.array([r[1] for r in R]); rows = [(n, i) for n, r in enumerate(R) for i, (m, _) in enumerate(r[5]) if m is not None]; n_ = np.array([n for n, _ in rows]); k = lot[n_]; y = np.array([R[n][4][i] == 1 for n, i in rows])          # lots by FONT: the font and the people are both left out of the fit

    def left_out(X):
        s = np.zeros(len(y))
        for q in range(6): s[k == q] = value(X[k == q], solve(X[k != q], y[k != q], RIDGE))
        page = [np.full(len(r[5]), np.nan) for r in R]
        for v, (n, i) in zip(s, rows): page[n][i] = v
        return page
    X = np.array([R[n][5][i][0] for n, i in rows]); alone = left_out(X); C = [context(s, np.array([z for _, z in r[5]])) if len(s) and not np.isnan(s).all() else [] for s, r in zip(alone, R)]; Y = np.array([C[n][i] for n, i in rows]); near = left_out(Y); res = {}
    for o in (1., 1.5, 2., 2.5):
        for d in (.75, 1.25, 1.75):
            t = {}
            for r, s, c in zip(R, alone, near):
                out = (np.nan_to_num(c, nan=-99) > d) & ((np.nan_to_num(s, nan=-99) > o).sum() >= 2); lab = np.array(r[4], int); q = t.setdefault(f"{r[3]}, {r[2]}", [0] * 6); q[0] += bool(out.any()); q[1] += 1; q[2] += int(((lab == 1) & ~out).sum()); q[3] += int(((lab >= 0) & ~out).sum()); q[4] += int(((lab == 0) & out).sum()); q[5] += int((lab == 0).sum())
            res[f"{o}, {d}"] = {"pages without print that change (scan, photo)": [f"{t[a][0]} of {t[a][1]}" for a in ("scan, none", "photo, none")], "print among the lines left": {a: round(v[2] / v[3], 3) for a, v in t.items() if "none" not in a}, "hand lines lost (scan, photo, form)": [round(sum(t[a][4] for a in g) / sum(t[a][5] for a in g), 4) for g in ([f"scan, {x}" for x in SHEETS], [f"photo, {x}" for x in SHEETS], ["form, form"])]}
            print(f"{o}, {d}", res[f"{o}, {d}"])
    FIT.write_text(json.dumps({"alone": solve(X, y, RIDGE), "with neighbours": solve(Y, y, RIDGE), "lines: print, other": [int(y.sum()), int((~y).sum())], "open, drop: of people and fonts left out of the fit": res}, indent=1) + "\n")


# ---- judging, once: 155 people who built nothing here, four fonts never used before, and the neat writers
def remember():
    """Do not look for the same lines twice on one page (three filters are compared). Changes no result."""
    find, number = L._grey_lines, measures; pages, lines = {}, {}

    def grey(img, *a, where=None, **k):
        q = (hash(img.tobytes()), img.shape, a, tuple(sorted(k.items())))
        if q not in pages: pages.clear() if len(pages) > 3 else None; w = {}; r = find(img, *a, where=w, **k); pages[q] = (r, w)
        (r, angle), w = pages[q]; where.update(w) if where is not None else None; return list(r), angle

    def num(l):
        q = (hash(l.tobytes()), l.shape)
        if q not in lines: lines.clear() if len(lines) > 300 else None; lines[q] = number(l)
        return lines[q]
    L._grey_lines = grey; globals()["measures"] = num


def compare(y, m):
    """One page: what there is to judge, and what each filter takes and leaves. m: the masks, or a function from boxes to labels."""
    F, a, _ = first_look(y); G, a2, at = looked_at(y); t = {a: None, a2: None} if callable(m) else {k: [turned(q, k) for q in m] for k in {a, a2}}; lab_of = lambda b, k: np.array(m(b) if callable(m) else labels(b, t[k]), int); n = lambda v: [int((v == k).sum()) for k in (0, 1)]; lab = lab_of(at, a2); r = {"found": n(lab)}
    for name, pr, hw in (("first", W.printed, W.handwritten), ("new", printed, handwritten)):
        out = pr(F); b, q = hw(y); k = lab_of(first_look(y)[2], a) if out.any() else lab
        if not out.any(): out = pr(G) if name == "new" else np.zeros(len(G), bool); left = a2
        else: left = a
        r[name] = {"out": int(out.sum()), "hand out": int((out & (k == 0)).sum()), "left": n(lab_of(q["at"], left)), "lines": len(b)}
    return r


def person(w, neat):
    """Every layout as scan and as stand-in photo; a page without print is photographed twice. Neat writers: three photos of everything."""
    import v18_blur_trial as T
    f = DIR / "judge" / f"{w}.json"
    if f.exists(): return json.loads(f.read_text())
    g = small(w); ttf = JUDGE_FONTS[T.seed(w, "font, photos") % 4]; R = []
    for form in ("scan", "photo"):
        for l in LAYOUTS:
            for d in range(1 if form == "scan" else 3 if neat else 2 if l is None else 1): y, m = made(g, l, ttf, form, lambda *a: np.random.default_rng(T.seed(w, str(l), form, "judge 42", d, *a))); R.append({"form": form, "layout": l or "none", "draw": d, **compare(y, m)})
    f.write_text(json.dumps({"font": ttf, "pages": R})); return json.loads(f.read_text())


def real_form(p):
    f = DIR / "judge" / f"form_{p['file'].stem}.json"
    if not f.exists(): y0 = top(p); f.write_text(json.dumps(compare(cv2.imread(str(p["file"]), 0), lambda b: [-1 if not k[3] else int(k[1] + k[3] / 2 < y0) for k in b])))
    return json.loads(f.read_text())


def ai_page():
    """The one AI page of the site under a printed passage, as stand-in photo: V9's score today, first filter, new filter. Three photos of each font."""
    import pypdfium2 as pdfium
    import v18_blur_trial as T
    from v18_photo import photo
    W.start(); g = pdfium.PdfDocument(str(W.ROOT / "demo/samples/ai-handwriting-page.pdf"))[0].render(scale=200 / 72).to_numpy(); g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY) if g.ndim == 3 else g; R = []
    for t in JUDGE_FONTS:
        for d in range(3): r = np.random.default_rng(T.seed("ai, photos", t, d)); y = photo(W.sheet(g, "passage", t, r)[0], r); R.append([t, *[W.score(x) for x in (L.page_lines(y), W.handwritten(y)[0], handwritten(y)[0])]])
    return R


def who_judges():
    import v18_blur_trial as T
    import v18_decoder_trial as D
    S = Path("/tmp/claude-0/s/539724089695/scratchpad"); key = json.loads(Path("outputs/v18/accused/key.json").read_text()); key = key.items() if isinstance(key, dict) else enumerate(key, 1); raters = [json.loads((S / f"rater{i}.json").read_text()) for i in (1, 2)]; P = T.people(); built = set(P["train"]); main = sorted({*P["limit"], *D.people()["decoder"]}); assert not built & set(main) and not set(P["test"]) & set(main)
    return main, sorted({w for n, w in key if all(W.w_neat(r, n) for r in raters)} - built)


def table(main, neat, R, forms):
    """Counts and rules from the saved pages."""
    pick = lambda who, form, ls, first=True: [p for w in who for p in R[w]["pages"] if p["form"] == form and p["layout"] in ls and (not first or p["draw"] == 0)]; s = lambda v, *k: sum(_get(p, k) for p in v); share = lambda a, b: round(a / max(b, 1), 4); res = {"people: judging, neat": [len(main), len(neat)]}

    def sheet_row(v):
        r = {"pages": len(v), "handwritten, printed lines found": [s(v, "found", 0), s(v, "found", 1)], "print without a filter": share(s(v, "found", 1), s(v, "found", 0) + s(v, "found", 1))}
        for f in ("first", "new"):
            h, p = s(v, f, "left", 0), s(v, f, "left", 1); r[f] = {"lines left: hand, print": [h, p], "print": share(p, h + p), "hand lines taken out": s(v, f, "hand out"), "share": share(s(v, f, "hand out"), s(v, "found", 0)), "pages with something taken out": sum(p_[f]["out"] > 0 for p_ in v)}
        return r
    for form in ("photo", "scan"):
        for l in SHEETS: res[f"{form}, {l}"] = sheet_row(pick(main, form, (l,)))
        res[f"{form}, all three"] = sheet_row(pick(main, form, SHEETS)); v = pick(main, form, ("none",), False); v = [p for p in v if p["draw"] < 2]; res[f"{form}, no print"] = {"pages": len(v), **{f: {"pages that change": sum(p[f]["out"] > 0 for p in v), "lines out": s(v, f, "out"), "hand lines out": s(v, f, "hand out")} for f in ("first", "new")}}
        for name, ls in (("sheets", SHEETS), ("no print", ("none",))): v = pick(neat, form, ls, False); res[f"neat writers, {form}, {name}"] = {"pages": len(v), "hand lines found": s(v, "found", 0), **{f: {"hand lines out": s(v, f, "hand out"), "share": share(s(v, f, "hand out"), s(v, "found", 0)), "people who lose a line": len({w for w in neat for p in pick([w], form, ls, False) if p[f]["hand out"]})} for f in ("first", "new")}}
    res["real forms"] = sheet_row(forms); e = res["scan, all three"]; rf = res["real forms"]; neat_ = {f"{form}, {n}": res[f"neat writers, {form}, {n}"]["new"]["share"] for form in ("scan", "photo") for n in ("sheets", "no print")}
    res["rules"] = {**{f"a {l}": res[f"photo, {l}"]["new"]["print"] <= .10 for l in SHEETS}, **{f"b {form}": res[f"{form}, no print"]["new"]["pages that change"] <= .01 * res[f"{form}, no print"]["pages"] for form in ("photo", "scan")}, "c": res["photo, all three"]["new"]["share"] <= .02, **{f"d {form}": x <= .01 for form, x in neat_.items()},
                    "e": e["new"]["print"] <= e["first"]["print"] and e["new"]["hand lines taken out"] <= e["first"]["hand lines taken out"], "f": rf["new"]["print"] <= rf["first"]["print"] and rf["new"]["lines left: hand, print"][0] >= rf["first"]["lines left: hand, print"][0]}; return res


def _get(p, k):
    for x in k: p = p[x]
    return p


def judge():
    import v18_pencil as P
    assert not OUT.exists(), "judged already"
    cv2.setNumThreads(1); (DIR / "judge").mkdir(parents=True, exist_ok=True); remember(); main, neat = who_judges(); R = {}
    for i, w in enumerate(sorted({*main, *neat})): R[w] = person(w, w in neat); print(i, w, flush=True)
    pages, who = P.cremma(); forms = [real_form(p) for p in pages if p["person"] in who["judge"]]; res = table(main, neat, R, forms); res["the AI page under a passage, stand-in photos: font, V9 today, first filter, new filter (limit 0.673)"] = ai_page(); OUT.write_text(json.dumps(res, indent=1) + "\n"); print(json.dumps(res["rules"], indent=1))


if __name__ == "__main__": build() if sys.argv[1:] == ["build"] else judge() if sys.argv[1:] == ["judge"] else print(__doc__)
