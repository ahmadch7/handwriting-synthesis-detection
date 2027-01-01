"""The formula of v18_worksheet.py: lines of handwriting and of print, measured and fitted. Build people and build fonts only.      python scripts/v18_worksheet_fit.py  -> results/v18_worksheet_fit.json"""
import json, sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
import v18_blur_trial as T  # noqa: E402
import v18_pencil as P  # noqa: E402
import v18_worksheet as W  # noqa: E402

NAMES = ("sans", "serif", "arial", "times", "arialb", "timesi")          # names of the six build fonts in the seeds


def made(j):
    """Lines of one page that is all handwriting or all print: as it is, sent by chat, or a stand-in photo."""
    from v18_photo import photo
    kind, i, name = j; cv2.setNumThreads(1); r = np.random.default_rng([40, i, kind == "hand", 0 if kind == "hand" else NAMES.index(name)]); form = ("raw", "chat", "photo")[i % 3]
    if kind == "hand": g = cv2.imread(f"data/csafe/{name}_s01_pLND_r01.png", 0); s = 2000 / max(g.shape); g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA); g = P.pencil(g, .75, r) if i % 4 == 3 else g
    else: rows = [W.TEXT[k] for k in r.permutation(len(W.TEXT))[:r.integers(6, 18)]]; g = W.block(W.BUILD_FONTS[NAMES.index(name)], rows, int(r.integers(20, 44)), 1545, int(r.integers(10, 80)), 250); g = np.vstack([g, np.full((max(2000 - len(g), 0), 1545), 250, np.uint8)]); g = cv2.GaussianBlur(g, (0, 0), r.uniform(.4, 1.1))
    g = photo(g, r) if form == "photo" else T.form_of(g, form, str(i), kind, name) if form != "raw" else g; return [(kind, name, f) for f in map(W.features, W.L.page_lines(g, pale=True)) if f]


def form_page(p):
    import re
    g = cv2.imread(str(p["file"]), 0); t = p["file"].with_suffix(".xml").read_text(encoding="utf-8"); y0 = min(int(float(v)) for b in re.findall(r"<TextLine\b.*?</TextLine>", t, re.S) for q in re.findall(r'<Polygon POINTS="([^"]+)"', b)[:1] for v in q.split()[1::2]) - 10; w = {}
    return [("hand" if w[id(l)][1] + w[id(l)][3] / 2 >= y0 else "print", p["person"], f) for l in W.L.page_lines(g, where=w) if (f := W.features(l))]


if __name__ == "__main__":
    pages, who = P.cremma(); J = [("hand", i, w) for i, w in enumerate(T.people()["train"])] + [("print", i, n) for n in NAMES for i in range(18)]
    with Pool(4) as p: R = [x for r in p.map(made, J, chunksize=4) for x in r] + [x for r in p.map(form_page, [x for x in pages if x["person"] in who["build"]], chunksize=1) for x in r]
    y = np.array([r[0] == "print" for r in R]); X = np.array([r[2] for r in R]); names = np.array([r[1] for r in R]); lot = {n: i % 6 for i, n in enumerate(np.random.default_rng(0).permutation(sorted(set(names))))}; k = np.array([lot[n] for n in names]); s = np.zeros(len(y))
    for f in range(6): q = W.solve(X[k != f], y[k != f]); s[k == f] = W.design(X[k == f], q)[0] @ np.array(q["weights"])
    fit = W.solve(X, y) | {"sure": float(np.quantile(s[~y], .99)), "maybe": float(np.quantile(s[~y], .95))}; fit["left out of the fit: print lines found at sure, at maybe"] = [round(float((s[y] > fit[a]).mean()), 3) for a in ("sure", "maybe")]; fit["lines"] = [int(y.sum()), int((~y).sum())]; W.FIT.write_text(json.dumps(fit, indent=1) + "\n"); print({a: b for a, b in fit.items() if a not in ("weights", "mean", "sd")})
