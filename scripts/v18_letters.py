"""V18 human study 2: how do the letters of one person vary inside a page?  (docs/v18_letters_plan.md)

    from v18_letters import page_numbers
    page_numbers(gray)  -> dict of numbers, or None when fewer than 40 separate letter-like marks can be measured

No text recognition, no weights. Repeated shapes are found by comparing the ink pieces of the page with each other.
Lengths are divided by the page's own median letter height and ink is levelled first, so darkness, paper, resolution
and page size should not matter (tests/test_v18_letters.py checks how far that holds)."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
from hwsd.preprocess.pipeline import binarize, estimate_skew_deg  # noqa: E402
from v18_csafe_study import even_ink  # noqa: E402

GRID, SPAN, CAP, MIN_PIECES = 32, 2.4, 320, 40
SAME = .55          # pieces closer than this count as the same shape (see the UJI check)


def canon(ink, mask):
    """An ink piece without its size, width and slant: 32 x 32, unit length. Also returns (log height, log width, slant)."""
    p = ink * mask; m = p.sum(); y, x = np.mgrid[:p.shape[0], :p.shape[1]].astype(np.float32)
    mx, my = (p * x).sum() / m, (p * y).sum() / m; a, b, c = (p * (x - mx) ** 2).sum() / m, (p * (x - mx) * (y - my)).sum() / m, (p * (y - my) ** 2).sum() / m
    sy, k = np.sqrt(c), b / np.sqrt(c); sx = np.sqrt(max(a - k * k, 1e-3))
    if sx < .3 * sy: return None                                              # l, 1, I: only a stroke, everything would match
    s = 2 * SPAN / GRID; f = max(sy, sx) * s; q = cv2.GaussianBlur(p, (0, 0), max(.4, .5 * f))
    M = np.float32([[sx * s, k * s, mx - SPAN * (sx + k)], [0, sy * s, my - SPAN * sy]])
    v = cv2.GaussianBlur(cv2.warpAffine(q, M, (GRID, GRID), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP), (0, 0), 1.).ravel()
    return v / np.linalg.norm(v), np.log(sy), np.log(sx), k / sy


def pieces(gray, ready=False):
    """All separate letter-like marks in reading order, or None. Columns: x, y(top), w, h, row, place in row.
    ready=True: the page is levelled and straight already."""
    g = gray if ready else even_ink(gray)
    if g is None: return None
    b = binarize(g); ang = 0 if ready else estimate_skew_deg(b)
    if abs(ang) >= .3:
        h, w = b.shape; M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1); b = cv2.warpAffine(b, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=255); g = cv2.warpAffine(g, M, (w, h), borderValue=255)
    n, lab, st, _ = cv2.connectedComponentsWithStats((b < 128).astype(np.uint8), connectivity=8); st = st[1:]
    big = st[:, 3] >= max(6, .004 * b.shape[0])
    if big.sum() < MIN_PIECES: return None
    H = float(np.median(st[big, 3])); keep = np.where(big & (st[:, 3] > .5 * H) & (st[:, 3] < 3 * H))[0]
    if len(keep) < MIN_PIECES: return None
    s = st[keep].astype(float); x, y, w, h = s[:, 0], s[:, 1], s[:, 2], s[:, 3]
    nxt = np.full(len(s), -1); gap = np.full(len(s), np.nan)                  # the next mark on the right that overlaps vertically
    for i in range(len(s)):
        o = (np.minimum(y + h, y[i] + h[i]) - np.maximum(y, y[i]) > .4 * np.minimum(h, h[i])) & (x > x[i]) & (x - x[i] - w[i] < 4 * H)
        if o.any(): j = np.where(o)[0]; j = j[np.argmin(x[j] - x[i] - w[i])]; nxt[i] = j; gap[i] = (x[j] - x[i] - w[i]) / H
    head = np.setdiff1d(np.arange(len(s)), nxt); seen, rows = np.zeros(len(s), bool), []
    for i in sorted(head, key=lambda i: y[i]):
        r = []
        while i >= 0 and not seen[i]: seen[i] = True; r.append(i); i = nxt[i]
        if r: rows.append(r)
    ink = 1 - g.astype(np.float32) / 255; shapes = {}
    order = [i for r in rows for i in r]
    use = [i for i in order if w[i] < 2.2 * H and w[i] > .2 * H]
    if len(use) > CAP: use = [use[i] for i in np.linspace(0, len(use) - 1, CAP).astype(int)]
    for i in use:
        a = 2; x0, y0, x1, y1 = int(max(x[i] - a, 0)), int(max(y[i] - a, 0)), int(x[i] + w[i] + a), int(y[i] + h[i] + a)
        L = lab[y0:y1, x0:x1]; other = (L > 0) & (L != keep[i] + 1); m = cv2.dilate((L == keep[i] + 1).astype(np.uint8), np.ones((3, 3))) * ~other
        c = canon(ink[y0:y1, x0:x1], m.astype(np.float32))
        if c is not None: shapes[i] = c
    return {"H": H, "x": x, "y": y, "w": w, "h": h, "gap": gap, "next": nxt, "rows": rows, "shapes": shapes}


def distances(V, size):
    """Shape distance between all pieces (0 = same, about 1 = unrelated); different sizes or proportions cannot match."""
    D = np.sqrt(np.maximum(2 - 2 * V @ V.T, 0)); far = (abs(size[:, None, 0] - size[None, :, 0]) > .5) | (abs(size[:, None, 1] - size[None, :, 1]) > .6) | (abs(size[:, None, 2] - size[None, :, 2]) > .6)
    D[far] = 9; np.fill_diagonal(D, 9); return D


def corr(a, b, least=12):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < least or a.std() < 1e-9 or b.std() < 1e-9: return None
    r = lambda v: np.argsort(np.argsort(v)).astype(float)
    return float(np.corrcoef(r(a), r(b))[0, 1])


def page_numbers(gray, detail=False, ready=False):
    p = pieces(gray, ready)
    if p is None: return None
    H, ids = p["H"], list(p["shapes"])
    if len(ids) < MIN_PIECES: return None
    V = np.stack([p["shapes"][i][0] for i in ids]); size = np.array([p["shapes"][i][1:] for i in ids]); D = distances(V, size); near = D.min(1)
    out = {"pieces": len(ids), "rows": sum(len(r) >= 6 for r in p["rows"]), "matched": float((near < SAME).mean()),
           "closest": float(np.median(near)), "closest_tenth": float(np.percentile(near, 10)), "closest_quarter": float(np.percentile(near, 25))}
    # the same shape again: up to three nearest pieces each, every pair once
    k = np.argsort(D, 1)[:, :3]; pr = sorted({(min(i, j), max(i, j)) for i in range(len(ids)) for j in k[i] if D[i, j] < SAME}); out["pairs"] = len(pr)
    a, b = (np.array([q[c] for q in pr], int) for c in (0, 1)); place = {i: n for n, i in enumerate(i for r in p["rows"] for i in r)}
    row = {i: n for n, r in enumerate(p["rows"]) for i in r}; pos = np.array([place[i] for i in ids]); yy = np.array([p["y"][i] / H for i in ids])
    ok = len(pr) >= 12; d = D[a, b] if ok else None; df = size[b] - size[a] if ok else None
    for n, c in (("height_var", 0), ("width_var", 1), ("slant_var", 2)): out[n] = float(np.median(abs(df[:, c]))) if ok else None
    out["shape_var"] = float(np.median(d)) if ok else None
    out["nearby_alike"] = corr(abs(pos[a] - pos[b]), d) if ok else None                       # above 0: copies close together look more alike
    out["size_drift"] = corr(yy[b] - yy[a], df[:, 0]) if ok else None; out["slant_drift"] = corr(yy[b] - yy[a], df[:, 2]) if ok else None
    same_next = []
    if ok:
        at = {i: n for n, i in enumerate(ids)}
        for i, j in pr:
            u, v = at.get(p["next"][ids[i]]), at.get(p["next"][ids[j]]); same_next.append(np.nan if u is None or v is None else float(D[u, v] < SAME) if u != v else np.nan)
        s = np.array(same_next); out["neighbour_effect"] = float(np.median(d[s == 0]) - np.median(d[s == 1])) if (s == 1).sum() >= 6 and (s == 0).sum() >= 6 else None
    else: out["neighbour_effect"] = None
    # base line and spacing, row by row
    res, lag, slopes, gaps, start = [], [], [], [], []
    for r in p["rows"]:
        if len(r) < 8: continue
        X, B = (p["x"][r] + p["w"][r] / 2) / H, (p["y"][r] + p["h"][r]) / H; q = np.abs(B - np.median(B)) < 1.5
        for _ in range(4):
            if q.sum() < 6: break
            f = np.polyfit(X[q], B[q], 1); e = B - np.polyval(f, X); q = abs(e - np.median(e[q])) < .3
        if q.sum() < 6: continue
        e = e[q] - e[q].mean(); res.append(e); slopes.append(f[0]); start.append(p["x"][r[0]] / H)
        if e.std() > 1e-6: lag.append(((e[1:] * e[:-1]).mean() / e.var(), len(e)))
        gaps.append(p["gap"][r])
    e = np.concatenate(res) if res else np.array([]); out["base_wobble"] = float(1.4826 * np.median(abs(e))) if len(e) >= 30 else None
    out["base_wander"] = float(np.average([v for v, _ in lag], weights=[n for _, n in lag])) if len(e) >= 30 and lag else None
    out["row_tilt_sd"] = float(np.degrees(np.std(slopes, ddof=1))) if len(slopes) >= 4 else None; out["left_edge_sd"] = float(np.std(start, ddof=1)) if len(start) >= 4 else None
    G = np.concatenate(gaps) if gaps else np.array([]); G = G[np.isfinite(G)]; s, w = G[G < .6], G[(G >= .6) & (G < 4)]
    out["letter_gap_sd"] = float(s.std()) if len(s) >= 20 else None; out["word_gap_cv"] = float(w.std() / w.mean()) if len(w) >= 10 else None
    if detail: return out, {"p": p, "ids": ids, "D": D, "pairs": pr}
    return out


LIMIT = .10          # fixed on development pages: 60 people 0.16 or higher in every capture, artificial pages 0.07 or lower


def looks_copied(numbers):
    """True when a quarter of the shapes have a near-identical twin on the page: a font or pasted letters.
    None when the page could not be measured. False is NOT evidence of a human writer."""
    return None if numbers is None else numbers["closest_quarter"] < LIMIT
