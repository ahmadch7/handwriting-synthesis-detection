"""V18 human study 1: how much does one person's writing vary, compared with other people's? (docs/v18_csafe_plan.md)

python scripts/v18_csafe_study.py --fit-only     development: the 30 fit writers, nothing is saved
python scripts/v18_csafe_study.py                the one full run -> results/v18_csafe.json

Human pages only. No detector, no weights, no text recognition. This cannot say anything about catching AI."""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from hwsd.preprocess.pipeline import binarize, deskew, flatten_illumination, page_lines  # noqa: E402

PAGES, LIST, OUT = Path("data/csafe"), Path("results/v18_csafe_writers.json"), Path("results/v18_csafe.json")
# Every length is divided by the page's own median letter height, so size and scan resolution drop out.
NAMES = ["pen_width", "letter_shape", "letter_shape_spread", "letter_fill", "height_spread", "slant", "slant_spread",
         "loops", "letter_gap", "word_gap", "joined", "flat_strokes"]
CAPTURES = ["faded", "shadow", "blur", "low_res_jpeg", "tilt"]


def capture(g, kind):
    """Simulated captures of a clean scan. Not real phone photos."""
    h, w = g.shape
    if kind == "faded": return (255 - (255 - g.astype(np.float32)) * .5).astype(np.uint8)
    if kind == "shadow": return (g * np.linspace(1, .45, w, dtype=np.float32)[None]).astype(np.uint8)
    if kind == "blur": return cv2.GaussianBlur(g, (0, 0), 2)
    if kind == "low_res_jpeg":
        s = cv2.resize(g, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        return cv2.imdecode(cv2.imencode(".jpg", s, [cv2.IMWRITE_JPEG_QUALITY, 50])[1], 0)
    if kind == "tilt": return cv2.warpAffine(g, cv2.getRotationMatrix2D((w / 2, h / 2), 4, 1), (w, h), borderValue=255)
    return g


def even_ink(g):
    """Same ink strength on every page: level the light, then stretch so that the page's darkest strokes become black.
    binarize() cuts at a fixed 60% of the paper brightness, so without this a page in faint ink loses its writing."""
    f = flatten_illumination(cv2.medianBlur(g, 3)); ink = f[f < .93]
    if len(ink) < 500: return None
    dark = float(np.percentile(ink, 10))
    return None if dark > .88 else (np.clip((f - dark) / (1 - dark), 0, 1) * 255).astype(np.uint8)


def iqr(x): return float(np.subtract(*np.percentile(x, [75, 25])))


def measure(g):
    """12 shape and spacing numbers of a page, or None with fewer than 40 letter-like marks."""
    g = even_ink(g)
    if g is None: return None
    ink = (deskew(binarize(g)) < 128).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(ink, connectivity=8)
    x, y, w, h, area = st[1:].T.astype(float)
    big = h >= max(8, .004 * g.shape[0])
    if big.sum() < 40: return None
    H = float(np.median(h[big])); keep = big & (h > .5 * H) & (h < 3 * H)
    if keep.sum() < 40: return None
    asp, fill = w[keep] / h[keep], area[keep] / (w[keep] * h[keep])
    # pen width: the distance transform along the stroke centres
    d = cv2.distanceTransform(ink, cv2.DIST_L2, 5); ridge = (d > 0) & (d >= cv2.dilate(d, np.ones((3, 3))))
    pen = 2 * float(np.median(d[ridge])) / H
    # stroke directions from the edges of the ink
    s = cv2.GaussianBlur(ink.astype(np.float32), (0, 0), max(1, H / 25))
    gx, gy = cv2.Sobel(s, cv2.CV_32F, 1, 0), cv2.Sobel(s, cv2.CV_32F, 0, 1); m = np.hypot(gx, gy); e = m > .3 * m.max()
    a, m = np.degrees(np.arctan2(gy[e], gx[e])), m[e]; a = (a + 90) % 180 - 90          # 0 = upright stroke
    up = abs(a) < 40; slant = float(np.average(a[up], weights=m[up])); sd = float(np.sqrt(np.average((a[up] - slant) ** 2, weights=m[up])))
    # holes inside marks (a, o, e, loops)
    cs, hi = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = sum(1 for c, q in zip(cs, hi[0]) if q[3] >= 0 and cv2.contourArea(c) > .005 * H * H)
    # gap to the next mark on the right that overlaps it vertically
    X, Y, W, T = x[keep], y[keep], w[keep], h[keep]; gaps = []
    for i in range(len(X)):
        same = (np.minimum(Y + T, Y[i] + T[i]) - np.maximum(Y, Y[i]) > .4 * np.minimum(T, T[i])) & (X > X[i])
        if same.any(): gaps.append(((X[same] - X[i] - W[i]) / H).min())
    gaps = np.array(gaps); gaps = gaps[gaps < 4]
    return [pen, float(np.median(asp)), iqr(asp), float(np.median(fill)), iqr(h[keep]) / H, slant, sd, holes / keep.sum(),
            float(np.median(gaps)), float(np.percentile(gaps, 90)), float((asp > 1.8).mean()), float(m[abs(a) > 65].sum() / m.sum())]


def work(job):
    cv2.setNumThreads(1); w, s, kind = job
    g = capture(cv2.imread(str(PAGES / f"{w}_s{s:02d}_pLND_r01.png"), 0), kind)
    online = len(page_lines(g))                                   # V9 as it is online: no second try for faint pages
    return job, measure(g), (online if online >= 4 else len(page_lines(g, rescue=True)), online)


def auc(pos, neg):
    """Chance that a random pos is smaller than a random neg."""
    p, n = np.asarray(pos)[:, None], np.asarray(neg)[None]
    return float((p < n).mean() + .5 * (p == n).mean())


def variation(F):
    """F: writers x 3 sessions x features -> (sd within a writer, sd between writers, share of the variance that is the writer)"""
    vw = F.var(1, ddof=1).mean(0); vb = np.maximum(F.mean(1).var(0, ddof=1) - vw / 3, 0)
    return np.sqrt(vw), np.sqrt(vb), vb / (vb + vw)


def pairs(F, scale):
    """Distances of same-writer and different-writer page pairs, always from different sessions."""
    same, diff = [], []
    for i in range(len(F)):
        for j in range(i, len(F)):
            for a in range(3):
                for b in range(3):
                    if a == b or (i == j and a > b): continue
                    (same if i == j else diff).append((i, j, float(np.sqrt((((F[i, a] - F[j, b]) / scale) ** 2).mean()))))
    return same, diff


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fit-only", action="store_true"); o = ap.parse_args()
    split = json.loads(LIST.read_text())["split"]
    if o.fit_only: split = {"fit": split["fit"]}
    jobs = [(w, s, "scan") for v in split.values() for w in v for s in (1, 2, 3)]
    jobs += [(w, s, k) for w in (split["fit"][:4] if o.fit_only else split["eval"]) for s in (1, 2, 3) for k in CAPTURES]
    with ProcessPoolExecutor(4) as ex: res = list(ex.map(work, jobs, chunksize=4))
    feat = {j: f for j, f, _ in res}; lines = {j: n for j, _, n in res}
    lost = [j for j, f in feat.items() if f is None]; print("pages that could not be measured:", lost)
    full = lambda ws, k="scan": np.array([[feat[w, s, k] for s in (1, 2, 3)] for w in ws if all(feat[w, s, k] for s in (1, 2, 3))])
    fit = full(split["fit"]); sw, sb, share = variation(fit)
    tab = {n: {"within": round(float(a), 4), "between": round(float(b), 4), "writer_share": round(float(c), 2)} for n, a, b, c in zip(NAMES, sw, sb, share)}
    for n, r in tab.items(): print(f"  {n:20s}", r)
    online = {j: n[1] for j, n in lines.items()}; lines = {j: n[0] for j, n in lines.items()}
    scan = [n for (w, s, k), n in lines.items() if k == "scan"]; print("scans with 4+ lines:", sum(n >= 4 for n in scan), "/", len(scan))
    if o.fit_only:
        s, d = pairs(fit, sw); print("fit AUC (optimistic)", auc([x[2] for x in s], [x[2] for x in d]))
        for k in CAPTURES:
            z = full(split["fit"][:4], k)
            if len(z) < 4: print(' ', k, 'not measurable for', 4 - len(z), 'writers'); continue
            z = (z - full(split["fit"][:4])) / sw
            print(f"  {k:13s} median shift in within-writer sd:", dict(zip(NAMES, np.median(z, (0, 1)).round(1).tolist())))
        return
    # human range: distance to the average fit page, limit = 95% of the calibration pages
    P = fit.reshape(-1, len(NAMES)); mu, C = P.mean(0), np.cov(P.T); C = .9 * C + .1 * np.diag(np.diag(C)); Ci = np.linalg.inv(C)
    dist = lambda f: float(np.sqrt((np.array(f) - mu) @ Ci @ (np.array(f) - mu)))
    cal = sorted(dist(feat[w, s, "scan"]) for w in split["cal"] for s in (1, 2, 3) if feat[w, s, "scan"])
    limit = cal[min(int(np.ceil(.95 * (len(cal) + 1))), len(cal)) - 1]
    inside = {k: sum(feat[w, s, k] is not None and dist(feat[w, s, k]) <= limit for w in split["eval"] for s in (1, 2, 3)) for k in ["scan"] + CAPTURES}
    E = full(split["eval"]); same, diff = pairs(E, sw); A = auc([x[2] for x in same], [x[2] for x in diff])
    rng, boot = np.random.default_rng(0), []
    for _ in range(1000):                                   # resample whole writers, not pages
        c = np.bincount(rng.integers(0, len(E), len(E)), minlength=len(E))
        ps, ws = np.array([x[2] for x in same]), np.array([c[x[0]] for x in same]); pd, wd = np.array([x[2] for x in diff]), np.array([c[x[0]] * c[x[1]] for x in diff])
        boot.append((((ps[:, None] < pd[None]) * ws[:, None]) * wd[None]).sum() / (ws.sum() * wd.sum()))
    flat, who = E.reshape(-1, len(NAMES)) / sw, np.repeat(np.arange(len(E)), 3)
    D = ((flat[:, None] - flat[None]) ** 2).sum(2); np.fill_diagonal(D, np.inf); near = int((who[D.argmin(1)] == who).sum())
    shift = {k: {n: round(float(v), 2) for n, v in zip(NAMES, np.median((full(split["eval"], k) - E) / sw, (0, 1)))} for k in CAPTURES if len(full(split["eval"], k)) == len(E)}
    n = 3 * len(split["eval"]); N = len(scan)
    rule = {"1 lines found on 95% of scans": sum(x >= 4 for x in scan) >= .95 * N, "2 at least 90% of new human pages inside the range": inside["scan"] >= .9 * n,
            "3 no capture loses more than 5 points": all(inside["scan"] - inside[k] <= .05 * n for k in CAPTURES), "4 same-writer AUC at least 0.80": A >= .8}
    out = {"pages": N, "not_measured": len(lost), "scans_with_4_lines": f"{sum(x >= 4 for x in scan)}/{N}",
           "capture_with_4_lines": {k: f"{sum(lines[w, s, k] >= 4 for w in split['eval'] for s in (1, 2, 3))}/{n}" for k in CAPTURES},
           "capture_with_4_lines_v9_online": {k: f"{sum(online[w, s, k] >= 4 for w in split['eval'] for s in (1, 2, 3))}/{n}" for k in ["scan"] + CAPTURES},
           "variation_fit_writers": tab, "inside_human_range_eval": {k: f"{v}/{n}" for k, v in inside.items()}, "same_writer_auc": round(A, 3),
           "same_writer_auc_95": [round(float(v), 3) for v in np.percentile(boot, [2.5, 97.5])], "nearest_page_is_same_writer": f"{near}/{len(flat)}",
           "median_shift_in_within_writer_sd": shift, "rule": {k: bool(v) for k, v in rule.items()}}
    OUT.write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps({k: v for k, v in out.items() if k != "variation_fit_writers"}, indent=1))


if __name__ == "__main__":
    main()
