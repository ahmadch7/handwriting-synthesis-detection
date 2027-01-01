"""Task AD (29): how soft is a page? Picture in, number out, before anything is cut.   Rules: docs/v18_page_softness_plan.md

    from v18_page_softness import page_softness, too_blurred
    page_softness(gray)          -> blur in pixels of a page with 1,024 pixels on its longer side (0.35 = sharp), or None: cannot measure
    too_blurred(gray)            -> True, False, or None

How: dark things thinner than a marker are kept (a closing takes away shadows, desk and large dark areas). At the steepest points of the darkest strokes three numbers are taken in each of six directions: how steep the
edge is for the depth of its ink, and how much of that is left after two known extra blurs. Pale ink changes neither. The worst direction counts, because a shaken photo is soft in one direction only. A short formula,
fitted on people who judge nothing, turns the three numbers and the width of the strokes into pixels.

python scripts/v18_page_softness.py build | line | judge | old"""
import json, pickle, sys
from pathlib import Path

import cv2
import numpy as np

WORK, FIT = 1600, Path(__file__).resolve().parent.parent / "results" / "v18_page_softness_fit.json"


DENSE = .45


def sparse(d):
    """Where dark things stand apart, as writing does. Wood, cloth and stone are dark nearly everywhere: mean squared / mean of squares is the share of the area that is covered."""
    n = int(80 / 1600 * max(d.shape)) | 1; d = np.maximum(d, 0); a, b = cv2.boxFilter(d, -1, (n, n)), cv2.boxFilter(d * d, -1, (n, n)); return a * a < DENSE * (b + 1)


def measure(g):
    """(steepness, left after 1.5, left after 3, width of the strokes) of the worst direction, or None."""
    if g is None or min(g.shape[:2]) < 64: return None
    if g.ndim == 3: g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    k = WORK / max(g.shape)
    if k < 1: g = cv2.resize(g, (round(g.shape[1] * k), round(g.shape[0] * k)), interpolation=cv2.INTER_AREA)
    u = 1024 / max(g.shape); g = cv2.GaussianBlur(g, (0, 0), .6).astype(np.float32); n = int(30 / 1600 * max(g.shape)) | 1; d = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((n, n), np.uint8)) - g; d[~sparse(d)] = 0; q = np.sort(d[d > 12])
    if len(q) < 200: return None
    top = float(q[int(.9 * (len(q) - 1))]); sobel = lambda a: (cv2.Sobel(a, cv2.CV_32F, 1, 0, scale=.125), cv2.Sobel(a, cv2.CV_32F, 0, 1, scale=.125)); gx, gy = sobel(g); G = np.sqrt(gx * gx + gy * gy); three = np.ones((3, 3), np.uint8)
    P = cv2.dilate(d, np.ones((7, 7), np.uint8)); E = (G >= cv2.dilate(G, three) - 1e-4) & (P > .5 * top) & (G > 2); wid = cv2.distanceTransform((d > .5 * top).astype(np.uint8), cv2.DIST_L2, 3); ridge = wid[(wid > 0) & (wid >= cv2.dilate(wid, three) - 1e-4)]
    if E.sum() < 300 or not len(ridge): return None
    gx, gy, G, P = gx[E], gy[E], G[E], P[E]; left = []
    for s in (1.5, 3.): hx, hy = sobel(cv2.GaussianBlur(cv2.resize(g, None, fx=1, fy=1), (0, 0), s)); hx, hy = hx[E], hy[E]; left.append(np.sqrt(hx * hx + hy * hy) / G)
    way = np.round((np.degrees(np.arctan2(gy, gx)) % 180) / 30).astype(int) % 6; steep = G / P; best = None
    for i in range(6):
        m = way == i
        if m.sum() < 40: continue
        v = [float(np.median(x[m])) for x in (steep, *left)]
        if best is None or v[0] < best[0]: best = v
    return None if best is None else (best[0] / u, best[1], best[2], max(float(np.median(ridge)) * 2 * u, .3))


def design(f):
    x = np.log(np.atleast_2d(np.asarray(f, float))); return np.array([np.ones(len(x)), *x.T] + [x[:, i] * x[:, j] for i in range(4) for j in range(i, 4)]).T


def number(f, coef=None):
    if f is None: return None
    c = json.loads(FIT.read_text())["coefficients"] if coef is None else coef; return float(np.exp(np.clip(design(f)[0] @ np.array(c), np.log(.2), np.log(4.))))


def page_softness(gray): return number(measure(gray))


def too_blurred(gray): v = page_softness(gray); return None if v is None else v > json.loads(FIT.read_text())["line"]


# ---- made-up conditions
def motion(g, px, degrees):
    """Shake in a straight line, as strong as a Gaussian of px: the same spread along its direction (length = 3.46 x px)."""
    L = px * max(g.shape) / 1024 * np.sqrt(12); n = int(np.ceil(L)) + 3 | 1; k = np.zeros((n, n), np.float32); c = n // 2
    for t in np.linspace(-.5, .5, 201) * L:
        x, y = c + t * np.cos(np.radians(degrees)), c + t * np.sin(np.radians(degrees)); i, j = int(np.floor(x)), int(np.floor(y)); a, b = x - i, y - j
        for p, q, w in ((i, j, (1 - a) * (1 - b)), (i + 1, j, a * (1 - b)), (i, j + 1, (1 - a) * b), (i + 1, j + 1, a * b)): k[min(q, n - 1), min(p, n - 1)] += w
    return cv2.filter2D(g, -1, k / k.sum(), borderType=cv2.BORDER_REPLICATE)


def blurred(g, way, px, degrees=0):
    from v18_blur_trial import blur
    from v18_train import soften
    return g if px <= 0 else blur(g, px) if way == "gauss" else soften(g, px * max(g.shape) / 1024, "disc") if way == "focus" else motion(g, px, degrees)


PENS, PAPERS = ("as written", "thick marker", "thin pen", "pale pen", "pencil"), ("plain", "lined", "grey grid", "dark grid", "dotted")


def pen(g, kind, r):
    if kind == "thick marker": n = max(int(round(max(g.shape) * r.uniform(.0015, .004))) | 1, 3); return cv2.erode(g, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)))
    if kind == "thin pen": return cv2.dilate(g, np.ones((3, 3), np.uint8))
    if kind == "pale pen": return (255 - (255. - g) * r.uniform(.25, .5)).astype(np.uint8)
    if kind == "pencil": z = cv2.GaussianBlur(r.random(g.shape, np.float32), (0, 0), 1.); z = (z - z.min()) / np.ptp(z); return (255 - (255. - g) * .55 * np.clip(.3 + 1.2 * z, 0, 1)).astype(np.uint8)
    return g


def look(g, kind, seed):
    """"scan", or a stand-in phone photo with its own blur (pixels of a 1,024-pixel page)."""
    if kind == "scan": return g, 0.
    from v18_photo import photo
    p, how = photo(g, np.random.default_rng(seed), tell=True); return p, float(np.hypot(how["blur"], how["shake"] / 3.46) * 1024 / 3300)


# ---- fitting
def sample(job):
    import glob

    import v18_blur_trial as T
    import v18_letters_make as M
    cv2.setNumThreads(1); w, i, fonts = job; r = np.random.default_rng(T.seed(w, i, "softness")); c = lambda a: a[int(r.integers(len(a)))]; g = pen(cv2.imread(f"data/csafe/{w}_s01_pLND_r01.png", 0), c(("as written",) + PENS), r); paper = c(("plain",) + PAPERS)
    if paper != "plain": g = M.on_paper(g, paper, seed=int(r.integers(1e9)))
    if r.random() < .15: g = M.with_print(g, c(sorted(glob.glob(fonts + "/*.ttf"))), c(("header", "label")), seed=int(r.integers(1e9)))
    kind = c(("scan", "phone")); g, own = look(g, kind, int(r.integers(1e9)))
    if kind == "scan": k = r.uniform(950, 2800) / max(g.shape); g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else g
    px = float(c((0, 0, .35, .7, 1., 1.3, 2.))); g = T.form_of(blurred(g, c(("gauss", "focus", "motion")), px, float(r.uniform(0, 180))), c(("raw", "chat", "jpeg75")), w, str(i)); return float(np.hypot(own, px)), kind, w, measure(g)


def build(fonts, per=24):
    """People: the 120 training people of the blur trial and the 60 who trained its decoders."""
    from concurrent.futures import ProcessPoolExecutor

    import v18_blur_trial as T
    from v18_decoder_trial import people as old
    W = T.people()["train"] + old()["decoder"]
    with ProcessPoolExecutor(4) as ex: R = [x for x in ex.map(sample, [(w, i, fonts) for w in W for i in range(int(per))], chunksize=4)]
    none = sum(x[3] is None for x in R); R = [x for x in R if x[3] is not None]; A = design([x[3] for x in R]); tot = np.array([x[0] for x in R]); phone = np.array([x[1] == "phone" for x in R]); y = np.log(np.hypot(tot, np.where(phone, .5, .35))); who = np.array([x[2] for x in R]); names = sorted(set(who))

    def solve(k): m, s = A[k].mean(0), A[k].std(0) + 1e-9; m[0], s[0] = 0, 1; B = (A[k] - m) / s; c = np.linalg.solve(B.T @ B + 1e-3 * k.sum() * np.diag(np.arange(A.shape[1]) > 0), B.T @ y[k]) / s; c[0] -= (c * m)[1:].sum(); return c
    p = np.zeros(len(y))
    for f in range(6): t = np.isin(who, names[f::6]); p[t] = A[t] @ solve(~t)
    sharp, bad = tot < .3, tot >= 1; lim = np.sort(p[sharp])[::-1][int(.05 * sharp.sum())]; c = solve(np.ones(len(y), bool)); res = {"coefficients": c.tolist(), "pages": len(y), "people": len(names), "cannot measure": none, "on people left out of the fit: blurred by 1 or more called, at 5% of sharp": round(float((p[bad] > lim).mean()), 3), "sharp scans, sharp photos called": [round(float((p[sharp & q] > lim).mean()), 3) for q in (~phone, phone)]}
    FIT.write_text(json.dumps(res, indent=1) + "\n"); print({k: v for k, v in res.items() if k != "coefficients"})


# ---- the line, and the judging
FORMS, WAYS, DIR, OUT = ("raw", "chat", "jpeg75"), ("gauss", "focus", "motion"), Path("outputs/v18/page_softness"), Path("results/v18_page_softness.json")
LEVELS = [("gauss", 0.), ("gauss", .35), ("gauss", .7), ("gauss", 1.), ("gauss", 2.), ("focus", .7), ("focus", 1.), ("focus", 2.), ("motion", .7), ("motion", 1.), ("motion", 2.)]


def person(job):
    """All numbers of one person: {"scan|gauss|1.0|chat": number or None, ...}"""
    import v18_blur_trial as T
    cv2.setNumThreads(1); w, path, full = job; f = DIR / full / f"{w}.json"
    if f.exists(): return
    c = json.loads(FIT.read_text())["coefficients"]; g0 = cv2.imread(path, 0); k = 2000 / max(g0.shape); g0 = cv2.resize(g0, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else g0; out = {}; way_ = (0, 45, 90, 135)[T.seed(w, "way") % 4]
    for kind in ("scan", "phone"):
        g, own = look(g0, kind, T.seed(w, "softness photo")); out[f"{kind}|own"] = own
        for how, px in LEVELS:
            b = blurred(g, how, px, way_)
            for form in FORMS: x = T.form_of(b, form, w, kind, how, str(px)); out[f"{kind}|{how}|{px}|{form}"] = number(measure(x), c); out.update({f"old|{kind}|{how}|{px}": old(x)} if full == "test" and form == "chat" and px != .35 else {})
    if full == "test":
        import v18_letters_make as M
        r = np.random.default_rng(T.seed(w, "pens"))
        for p in PENS:
            h = pen(g0, p, r)
            for px in (0., 1.): out[f"pen|{p}|{px}"] = number(measure(blurred(h, "gauss", px)), c)
        for p in PAPERS:
            h = g0 if p == "plain" else M.on_paper(g0, p, seed=T.seed(w, p))
            for px in (0., 1.): out[f"paper|{p}|{px}"] = number(measure(blurred(h, "gauss", px)), c)
        g9 = cv2.imread(path, 0)
        for size in (1000, 1600, 2800):
            s = size / max(g9.shape); h = cv2.resize(g9, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g9
            for px in (0., 1.): out[f"size|{size}|{px}"] = number(measure(blurred(h, "gauss", px)), c)
    f.write_text(json.dumps(out))


def old(x):
    """The blur check of Task E: sharpness of the lines V9 reads; None without 4 lines."""
    from hwsd.detector.lines import normalize_text_height, page_sharpness
    from hwsd.preprocess.pipeline import page_lines
    L = [normalize_text_height(l) for l in page_lines(x)]; return None if len(L) < 4 or (s := page_sharpness(L)) is None else float(s)


def run(part, jobs):
    from concurrent.futures import ProcessPoolExecutor
    (DIR / part).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as ex: list(ex.map(person, [(w, p, part) for w, p in jobs]))
    return [json.loads((DIR / part / f"{w}.json").read_text()) for w, _ in jobs]


ORDINARY = .5


def called(R, line, kind, how, pxs, forms, ordinary=True):
    """Share called too blurred, and how many could not be measured."""
    v = [r[f"{k}|{how}|{px}|{f}"] for r in R for k in kind if k == "scan" or not ordinary or r["phone|own"] <= ORDINARY for px in pxs for f in forms]; m = [x for x in v if x is not None]; return float(np.mean([x > line for x in m])) if m else float("nan"), len(v) - len(m), len(v)


def line():
    import v18_blur_trial as T
    R = run("line", [(w, f"data/csafe/{w}_s01_pLND_r01.png") for w in T.people()["limit"]]); best = (9.,)
    for t in np.arange(.4, 1.1, .005): a = max(called(R, t, (k,), "gauss", (0.,), FORMS)[0] for k in ("scan", "phone")); b = min(called(R, t, ("scan", "phone"), h, (1., 2.), FORMS)[0] for h in WAYS); best = min(best, (max(a / .05, (1 - b) / .10), round(float(t), 3), round(a, 3), round(b, 3)))
    F = json.loads(FIT.read_text()); F |= {"line": best[1], "on the 95 people of the line: worst share of sharp pages called, worst share of blurred pages called": best[2:]}; FIT.write_text(json.dumps(F, indent=1) + "\n"); print("line", best)


def judge():
    import v18_blur_trial as T
    assert not OUT.exists(), "judged already"
    R = run("test", [(w, f"data/csafe_new/{w}_s01_pWOZ_r02.png") for w in T.people()["test"]]); L = json.loads(FIT.read_text())["line"]; s = lambda *a, **k: round(called(R, L, *a, **k)[0], 3); both = ("scan", "phone"); res = {"people": len(R), "line": L, "stand-in photos that count as ordinary": sum(r["phone|own"] <= ORDINARY for r in R)}
    res["1 blurred by 1 or 2 pixels, called"] = {h: {"all": s(both, h, (1., 2.), FORMS), **{f: s(both, h, (1., 2.), (f,)) for f in FORMS}, "1 pixel": s(both, h, (1.,), FORMS), "2 pixels": s(both, h, (2.,), FORMS)} for h in WAYS}; res["2 unblurred, called"] = {k: {f: s((k,), "gauss", (0.,), (f,)) for f in FORMS} for k in both}; res["reported: 0.35 and 0.7 pixels, called"] = {k: {"gauss 0.35": s((k,), "gauss", (.35,), FORMS), **{f"{h} 0.7": s((k,), h, (.7,), FORMS) for h in WAYS}} for k in both}
    blurry = [r[f"phone|gauss|0.0|{f}"] for r in R if r["phone|own"] > ORDINARY for f in FORMS]; res["photos with more than 0.5 pixel of their own blur, called"] = [round(float(np.mean([x > L for x in blurry if x is not None])), 3), len(blurry) // 3]
    up = lambda h, a, b: [r[f"{k}|{h}|{b}|raw"] > r[f"{k}|{'gauss' if a == 0. else h}|{a}|raw"] for r in R for k in both if None not in (r[f"{k}|{h}|{b}|raw"], r[f"{k}|{'gauss' if a == 0. else h}|{a}|raw"])]; res["3 rises on the same page"] = {h: {f"{a} to {b}": round(float(np.mean(up(h, a, b))), 3) for a, b in ((0., .7), (.7, 1.), (1., 2.))} for h in WAYS}
    res["4 cannot measure, unblurred"] = {k: round(called(R, L, (k,), "gauss", (0.,), FORMS)[1] / max(called(R, L, (k,), "gauss", (0.,), FORMS)[2], 1), 3) for k in both}
    share = lambda key: [round(float(np.mean([r[key] > L for r in R if r[key] is not None])), 3), sum(r[key] is None for r in R)]; med = lambda key: round(float(np.median([r[key] for r in R if r[key] is not None])), 3); res["apart: unblurred called, not measured, 1 pixel called, not measured, median of both"] = {f"{a} {p}": [*share(f"{a}|{p}|0.0"), *share(f"{a}|{p}|1.0"), med(f"{a}|{p}|0.0"), med(f"{a}|{p}|1.0")] for a, P in (("pen", PENS), ("paper", PAPERS), ("size", (1000, 1600, 2800))) for p in P}
    from v18_photo import draw
    top = [(lambda d: d["desk"] if d["border"] else "no desk")(draw(np.random.default_rng(T.seed(w, "softness photo")))) for w in T.people()["test"]]; res["sharp ordinary photos by desk: people, called (of three forms)"] = {d: [sum(a == d and r["phone|own"] <= ORDINARY for a, r in zip(top, R)), round(float(np.mean([r[f"phone|gauss|0.0|{f}"] > L for a, r in zip(top, R) if a == d and r["phone|own"] <= ORDINARY for f in FORMS if r[f"phone|gauss|0.0|{f}"] is not None])), 3)] for d in sorted(set(top))}
    res["blurred by 1 or 2 pixels, not measured"] = {h: list(called(R, L, both, h, (1., 2.), FORMS)[1:]) for h in WAYS}
    o = lambda k, h, px: [r[f"old|{k}|{h}|{px}"] for r in R if k == "scan" or r["phone|own"] <= ORDINARY]; res["old blur check (0.24), as sent by chat: called, without 4 lines, of"] = {f"{k}, {h} {px}": [round(float(np.mean([x < .24 for x in o(k, h, px) if x is not None])), 3) if any(x is not None for x in o(k, h, px)) else None, sum(x is None for x in o(k, h, px)), len(o(k, h, px))] for k in both for h, px in LEVELS if px != .35}; res["the new number on the same pages, as sent by chat"] = {f"{k}, {h} {px}": s((k,), h, (px,), ("chat",)) for k in both for h, px in LEVELS if px != .35}
    res["curve: line, unblurred called (worse of scan and photo), blurred called (worst way)"] = [[round(float(t), 2), round(max(called(R, t, (k,), "gauss", (0.,), FORMS)[0] for k in both), 3), round(min(called(R, t, both, h, (1., 2.), FORMS)[0] for h in WAYS), 3)] for t in np.arange(.45, 1.0, .05)]
    a = res["1 blurred by 1 or 2 pixels, called"]; ap = res["apart: unblurred called, not measured, 1 pixel called, not measured, median of both"]; res["rules"] = {"1": min(v for x in a.values() for k, v in x.items() if k in ("all", *FORMS)) >= .9, "2": max(v for x in res["2 unblurred, called"].values() for v in x.values()) <= .05, "3": min(v for x in res["3 rises on the same page"].values() for v in x.values()) >= .95, "4": max(res["4 cannot measure, unblurred"].values()) <= .02}
    res["proved wrong"] = {"a pen or a paper is called blurred": [k for k, v in ap.items() if v[0] > .10], "a pen or a paper hides blur": [k for k, v in ap.items() if v[2] < .80], "shake caught 15 points less than the Gaussian": a["motion"]["all"] <= a["gauss"]["all"] - .15}; OUT.write_text(json.dumps(res, indent=1) + "\n"); print(json.dumps(res, indent=1))


OLD = [("gauss", 0.), ("gauss", .7), ("gauss", 1.), ("gauss", 2.), ("focus", 1.), ("motion", 1.)]


def old_one(job):
    """The old check of one person, as it runs in the detector. (The first judging gave it lines of the wrong size; only that part is replaced.)"""
    import v18_blur_trial as T
    cv2.setNumThreads(1); w, path = job; f = DIR / "old" / f"{w}.json"
    if f.exists(): return json.loads(f.read_text())
    g0 = cv2.imread(path, 0); k = 2000 / max(g0.shape); g0 = cv2.resize(g0, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else g0; way_ = (0, 45, 90, 135)[T.seed(w, "way") % 4]; out = {}
    for kind in ("scan", "phone"):
        g, out[f"{kind}|own"] = look(g0, kind, T.seed(w, "softness photo"))
        for how, px in OLD:
            b = blurred(g, how, px, way_)
            for form in ("raw", "chat"): out[f"{kind}|{how}|{px}|{form}"] = old(T.form_of(b, form, w, kind, how, str(px)))
    f.write_text(json.dumps(out)); return out


def old_again():
    from concurrent.futures import ProcessPoolExecutor

    import v18_blur_trial as T
    (DIR / "old").mkdir(exist_ok=True); W = T.people()["test"]
    with ProcessPoolExecutor(4) as ex: O = list(ex.map(old_one, [(w, f"data/csafe_new/{w}_s01_pWOZ_r02.png") for w in W]))
    N = [json.loads((DIR / "test" / f"{w}.json").read_text()) for w in W]; L = json.loads(FIT.read_text())["line"]; res = json.loads(OUT.read_text()); tab = {}
    for form in ("raw", "chat"):
        for k in ("scan", "phone"):
            for how, px in OLD: key = f"{k}|{how}|{px}|{form}"; I = [i for i, o in enumerate(O) if k == "scan" or o["phone|own"] <= ORDINARY]; v = [O[i][key] for i in I]; tab[f"{form}: {k}, {how} {px}"] = {"pages": len(I), "no 4 lines": sum(x is None for x in v), "old check stops": sum(x is not None and x < .24 for x in v), "lets through": sum(x is not None and x >= .24 for x in v), "new number calls": sum(N[i][key] is not None and N[i][key] > L for i in I)}
    res.pop("old blur check (0.24), as sent by chat: called, without 4 lines, of", None); res["old blur check (0.24) and the new number on the same pages"] = tab; OUT.write_text(json.dumps(res, indent=1) + "\n")
    for k, v in tab.items(): print(k, list(v.values()))


if __name__ == "__main__":
    {"build": build, "line": lambda: line(), "judge": lambda: judge(), "old": old_again}[sys.argv[1]](*sys.argv[2:])
