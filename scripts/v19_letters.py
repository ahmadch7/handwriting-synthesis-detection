"""V19 task 58: is this page set from copied letters?  A second voter beside the reader.  (docs/v19_letters_plan.md)

    from v19_letters import page_check, LIMIT
    page_check(gray)  -> {"value": float or None, "pieces": int}       gray: 2-D uint8, the whole page as it came. Flagged: value >= LIMIT

A hand never makes the same letter twice. So all letter-like marks of ONE page are compared with each other. Size, width, slant, tilt, place, ink
and stroke width are taken out of every pair (tangent distance), and what is left is divided by how sharp the picture is: the number is then how far
the two strokes lie apart, as a share of the letter height, and blur hardly changes it. None: fewer than LEAST marks can be compared, or no writing.
No text is read, no file is opened, nothing is random."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
from hwsd.preprocess.pipeline import binarize, estimate_skew_deg  # noqa: E402
from v18_letters import GRID, canon, even_ink  # noqa: E402
from v18_print import marks, without_grid  # noqa: E402

SIDE, LEAST, CAP, FLOOR, NEAR = 1800, 80, 400, .02, 5
NAMES = ["tenth", "quarter", "gap"]
MEAN, SPREAD, WEIGHT, BIAS = [-0.2979, -0.0769, -0.5062], [0.2447, 0.2586, 0.0955], [-0.4413, -0.4413, -0.3531], -0.153
LIMIT = 2.26          # highest of 2,658 honest pages of 320 people, and a tenth more


def levelled(gray):
    """At most SIDE pixels long, even ink, no ruling, straight rows; None without ink."""
    s = SIDE / max(gray.shape); g = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray
    if min(g.shape) < 60: return None
    g = even_ink(g)
    if g is None: return None
    g = without_grid(g); a = estimate_skew_deg(binarize(g)); h, w = g.shape
    return cv2.warpAffine(g, cv2.getRotationMatrix2D((w / 2, h / 2), a, 1), (w, h), borderValue=255) if abs(a) >= .3 else g


def pieces(g):
    """Letter-like marks: pictures (n x 1024, unit length) without size, width and slant; (log height, log width, slant); boxes."""
    lab, st, _ = marks(g); ids = np.array([i for i in range(1, len(st)) if 7 <= st[i, 3] < .12 * g.shape[0]], int); V, S, B = [], [], []
    if len(ids) >= 5:
        H = np.median(st[ids, 3]); ids = ids[(st[ids, 3] > .5 * H) & (st[ids, 3] < 3 * H)]; H = np.median(st[ids, 3]); ids = ids[(st[ids, 2] > .2 * H) & (st[ids, 2] < 2.2 * H)]; ink = 1 - g.astype(np.float32) / 255
        if len(ids) > CAP: ids = ids[np.linspace(0, len(ids) - 1, CAP).astype(int)]
        for i in ids:
            x, y, w, h = st[i, :4]; x0, y0 = max(x - 2, 0), max(y - 2, 0); q = lab[y0:y + h + 2, x0:x + w + 2]; m = cv2.dilate((q == i).astype(np.uint8), np.ones((3, 3), np.uint8)) * ~((q > 0) & (q != i)); c = canon(ink[y0:y + h + 2, x0:x + w + 2], m.astype(np.float32))
            if c is not None: V.append(c[0]); S.append(c[1:]); B.append(st[i, :4])
    return np.array(V, np.float32).reshape(-1, GRID * GRID), np.array(S, float).reshape(-1, 3), np.array(B, int).reshape(-1, 4)


def differences(V, S):
    """How far apart the strokes of two marks lie once everything a program changes for free is taken out. Unit: one cell of the small picture, about 4% of a letter's height."""
    v = V.reshape(-1, GRID, GRID); dy, dx = np.gradient(v, axis=(1, 2)); c = ((np.arange(GRID) - (GRID - 1) / 2) / 8).astype(np.float32); X, Y = c[None, None], c[None, :, None]
    T = np.stack([q.reshape(len(v), -1) for q in (v, dx, dy, dx * X, dx * Y, dy * X, dy * Y, np.gradient(dx, axis=2) + np.gradient(dy, axis=1))], 2)
    Q = np.linalg.qr(T.astype(np.float64))[0].astype(np.float32); edge = (dx ** 2 + dy ** 2).sum((1, 2)) / 2; A = np.maximum(2 - 2 * V @ V.T, 0)
    for i in range(len(V)): A[i] -= (((V - V[i]) @ Q[i]) ** 2).sum(1)
    U = np.sqrt(np.maximum((A + A.T) / 2, 0) / ((edge[:, None] + edge[None]) / 2)); d = abs(S[:, None] - S[None]); U[(d[..., 0] > .5) | (d[..., 1] > .6) | (d[..., 2] > .6)] = 99; np.fill_diagonal(U, 99); return U


def numbers(gray):
    """(features, number of pieces); features None when the page cannot be measured"""
    g = levelled(gray)
    if g is None: return None, 0
    V, S, _ = pieces(g); n = len(V)
    if n < LEAST: return None, n
    o = np.log(np.maximum(np.sort(differences(V, S), 1)[:, :NEAR + 1], FLOOR)); a = o[:, 0]; half = np.argsort(a, kind="stable")[:max(10, n // 2)]
    return [float(np.percentile(a, 10)), float(np.percentile(a, 25)), float(np.median((a - o[:, NEAR])[half]))], n


def score(f): return float(BIAS + sum(w * (x - m) / s for x, m, s, w in zip(f, MEAN, SPREAD, WEIGHT)))


def page_check(gray):
    f, n = numbers(gray); return {"value": None if f is None else score(f), "pieces": n}
