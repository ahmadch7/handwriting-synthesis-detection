"""Task AP (39): the worksheet filter on photos. A line is compared with its neighbours and its page, not with one fixed limit.   Rules: docs/v18_worksheet_photo_plan.md

    from v18_worksheet_photo import handwritten          as in v18_worksheet.py, with the second look at the page
python scripts/v18_worksheet_photo.py build | judge DIR_OF_SMHD      -> results/v18_worksheet_photo_fit.json, results/v18_worksheet_photo.json"""
import json, sys
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
import v18_worksheet as W  # noqa: E402

FIT, OUT, DIR, L = W.ROOT / "results/v18_worksheet_photo_fit.json", W.ROOT / "results/v18_worksheet_photo.json", Path("outputs/v18/worksheet_photo"), W.L


def first(lines, f=None):
    """The score of every line by itself (v18_worksheet.py), NaN where it has too few letters, and its letter size."""
    f = f or json.loads(W.FIT.read_text()); F = [W.features(l) for l in lines]
    return np.array([np.nan if x is None else float((W.design(np.array([x]), f)[0] @ np.array(f["weights"]))[0]) for x in F]), np.array([np.nan if x is None else x[9] * l.shape[0] for x, l in zip(F, lines)])


def context(s, size):
    """Seven numbers for every line that has a score: itself, the line above and below, the page's highest, lowest and middle score, and its letters against the page's."""
    n = len(s); v = s[~np.isnan(s)]; near = lambda i, d: next((s[j] for j in range(i + d, n if d > 0 else -1, d) if not np.isnan(s[j])), s[i]); mid = np.nanmedian(size)
    return [None if np.isnan(s[i]) else [s[i], near(i, -1), near(i, 1), float(np.percentile(v, 90)), float(np.percentile(v, 10)), float(np.median(v)), float(np.log(size[i] / mid))] for i in range(n)]


def printed(lines, fit=None):
    """Two lines at least, as before; otherwise nothing on the page is print."""
    f = fit or json.loads(FIT.read_text()); out = np.zeros(len(lines), bool)
    if len(lines) < 2: return out
    s, size = first(lines)
    if np.isnan(s).all(): return out
    for i, x in enumerate(context(s, size)): out[i] = x is not None and (W.design(np.array([x]), f)[0] @ np.array(f["weights"]))[0] > f["limit"]
    return out if out.sum() >= 2 else np.zeros(len(lines), bool)


def handwritten(gray, pale=True):
    old = W.printed; W.printed = lambda lines, fit=None: printed(lines)
    try: return W.handwritten(gray, pale=pale)
    finally: W.printed = old


# ---- labelled pages: the same photo taken of two masks, one black where print stands and one black where the hand stands
def page(g, layout, ttf, form, key):
    """(lines, label of each line: 1 print, 0 hand, -1 neither: table, edge, empty)"""
    import v18_blur_trial as T
    from v18_photo import photo
    r = lambda *a: np.random.default_rng(T.seed(*key, *a)); rows = []
    if layout: y, rows = W.sheet(g, layout, ttf, r("sheet"))
    else: y = g
    mark = np.zeros(len(y), bool)
    for a, b in rows: mark[a:b] = True
    low = (y < .8 * np.percentile(y, 75)); m = [np.where((low & (mark if k else ~mark)[:, None]), 0, 255).astype(np.uint8) for k in (0, 1)]; m = [cv2.erode(q, np.ones((9, 9), np.uint8)) for q in m]
    if form == "photo": y = photo(y, r("photo")); m = [photo(q, r("photo")) for q in m]
    w = {}; F, a = L._grey_lines(y, drop_slivers=True, where=w); F = [l for l in F if l.shape[1] >= 96]; lab = []; h, wd = y.shape
    if abs(a) >= .3: M = cv2.getRotationMatrix2D((wd / 2, h / 2), a, 1.); m = [cv2.warpAffine(q, M, (wd, h), borderValue=255) for q in m]
    for l in F:
        x0, y0, b, c = (int(v) for v in w[id(l)][:4]); q = [cv2.GaussianBlur(k[y0:y0 + c, x0:x0 + b], (0, 0), 1) for k in m]; d = [float((255. - z).mean()) for z in q]; both = np.minimum(*[255. - z for z in q]).mean()          # dark in both pictures = table or shadow
        hand, pr = d[0] - both, d[1] - both; lab.append(-1 if max(hand, pr) < 6 else int(pr > hand))
    return F, lab


def measure(j):
    w, layout, form, i = j; cv2.setNumThreads(1); g = cv2.imread(f"data/csafe/{w}_s01_pLND_r01.png", 0); k = 2000 / max(g.shape); g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA); F, lab = page(g, layout, W.BUILD_FONTS[i % 6], form, (w, str(layout), form, "build")); s, z = first(F) if F else (np.array([]), np.array([])); return [w, layout or "none", form, lab, s.tolist(), z.tolist()]


def build():
    from multiprocessing import Pool

    import v18_blur_trial as T
    J = [(w, l, f, i) for i, w in enumerate(T.people()["train"]) for f, ls in (("photo", ("passage", "header", "questions", None)), ("scan", ("passage", "header", None))) for l in ls]
    with Pool(4) as p: R = p.map(measure, J, chunksize=4)
    DIR.mkdir(parents=True, exist_ok=True); (DIR / "build.json").write_text(json.dumps(R)); X, y, who, pg = [], [], [], []
    for n, (w, l, f, lab, s, z) in enumerate(R):
        if len(s) < 2 or np.isnan(np.array(s, float)).all(): continue
        for x, t in zip(context(np.array(s, float), np.array(z, float)), lab):
            if x is not None: X.append(x); y.append(t == 1); who.append(w); pg.append(n)
    X, y, who, pg = np.array(X), np.array(y), np.array(who), np.array(pg); lot = {n: i % 6 for i, n in enumerate(np.random.default_rng(0).permutation(sorted(set(who))))}; k = np.array([lot[n] for n in who]); s = np.zeros(len(y))
    for f in range(6): q = W.solve(X[k != f], y[k != f]); s[k == f] = W.design(X[k == f], q)[0] @ np.array(q["weights"])
    none = {n for n, r in enumerate(R) if r[1] == "none"}; res = {}
    for lim in np.arange(-2, 6.01, .25):          # of people left out of the fit: pages without print that change, print found, hand lines lost
        hit = s > lim; two = np.array([hit[pg == n].sum() >= 2 for n in range(len(R))]); hit &= two[pg]; bad = {f: [sum(two[n] for n in none if R[n][2] == f), sum(R[n][2] == f for n in none)] for f in ("scan", "photo")}; form = np.array([R[n][2] for n in pg]); res[round(float(lim), 2)] = [bad["scan"][0], bad["photo"][0], *[round(float(hit[y & (form == f)].mean()), 3) for f in ("scan", "photo")], *[round(float(hit[~y & (form == f) & ~np.isin(pg, list(none))].mean()), 4) for f in ("scan", "photo")]]
    ok = [l for l, v in res.items() if v[0] <= 1 and v[1] <= 1]; fit = W.solve(X, y) | {"limit": min(ok), "by limit: pages without print that change (scan, photo, of 120 each), print lines found (scan, photo), hand lines lost on sheets (scan, photo)": res}; FIT.write_text(json.dumps(fit, indent=1) + "\n"); print("limit", min(ok)); [print(a, b) for a, b in res.items()]


if __name__ == "__main__":
    build() if sys.argv[1] == "build" else judge(sys.argv[2])
