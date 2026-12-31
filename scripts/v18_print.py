"""Task D (version 4): lift ruled and squared paper lines, find the printed text of a page, so that letters are compared only inside the handwriting (docs/v18_print_plan.md).

    from v18_print import page_numbers, kind
    n = page_numbers(gray)      as in v18_letters.py, with printed text left out; also letter_px, printed_share
    kind(n)                     "copied" | "varies" | None (cannot be judged)

Printed letters are near-exact copies, like pasted ones. What tells them apart is the rest of the page: on a form or worksheet
some REGIONS are copies and the others are not; on a pasted page everything is. So copies are only taken out when what is left
looks like a hand by itself, or is joined writing that cannot be compared at all. When too little is left the answer is None, never "copied"."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
import v18_letters as L  # noqa: E402
from hwsd.preprocess.pipeline import INK_THRESHOLD, binarize, drop_junk_components, estimate_skew_deg, flatten_illumination, remove_rules  # noqa: E402

TWIN, REGION, HAND, LEAST, OTHER, DOUBT, MIXED, RULED, MAX_MARKS = L.LIMIT, .35, .15, 10, .15, .10, .10, 18, 1400


def paper_lines(g):
    """Thin, long, straight, nearly level or upright pieces of a levelled page: ruling and squares. Letters bend or are too short.
    Looked for at three darkness levels, because a dark line in a soft photo is only thin near its core."""
    side = max(g.shape); t, n = max(3, round(side / 600)), max(25, side // 45); out = np.zeros(g.shape, np.uint8)
    for cut in (238, 205, 165):
        m = (g < cut).astype(np.uint8)
        for up in (False, True):
            a = m.T if up else m; thin = a & (1 - cv2.morphologyEx(a, cv2.MORPH_OPEN, np.ones((t + 2, 1), np.uint8))); wide = cv2.dilate(thin, np.ones((3, 1), np.uint8))        # a tilt of 1 in 25 stays inside
            wide = cv2.morphologyEx(wide, cv2.MORPH_CLOSE, np.ones((1, 4 * t + 1), np.uint8))                     # crossings interrupt a line
            o = cv2.morphologyEx(wide, cv2.MORPH_OPEN, np.ones((1, n), np.uint8)) & thin; out |= o.T if up else o
    return out


def without_grid(g):
    """The page with its ruling lifted to paper white, or the same object when it has none.

    The lines are lighter than the writing on nearly all paper. Everything as light as they are becomes paper, so crossings and broken
    pieces go too. When the lines are as dark as the ink, only the long straight pieces can be taken out."""
    line = paper_lines(g)
    if line.sum() < RULED * max(g.shape) * max(2, max(g.shape) / 1500): return g                     # development pages without ruling stayed below 90% of this, ruled full-size pages were far above
    level = float(np.percentile(g[line > 0], 25)); dark = g[(g < 160) & (cv2.dilate(line, np.ones((5, 5), np.uint8)) == 0)]
    if len(dark) < 300: return g
    ink = float(np.percentile(dark, 25))
    if level - ink > 45: return cv2.LUT(g, np.clip((np.arange(256) - ink * .5) / (level - 4 - ink * .5) * 255, 0, 255).astype(np.uint8))
    out = g.copy(); out[cv2.dilate(line, np.ones((3, 3), np.uint8)) > 0] = 255; return out


def marks(g):
    """Every mark of a levelled page, print of any size included, in runs of neighbours along a row."""
    # binarize() without its step against punched holes, which also deletes the first and last letters of dense rows
    ink = drop_junk_components(remove_rules((flatten_illumination(cv2.medianBlur(g, 3)) < INK_THRESHOLD).astype(np.uint8))); n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8); h = st[:, 3]
    ids = [i for i in range(1, n) if h[i] >= 7 and h[i] < .12 * g.shape[0] and st[i, 2] < 2.6 * h[i]]
    if len(ids) > MAX_MARKS: ids = sorted(ids, key=lambda i: -h[i])[:MAX_MARKS]
    return lab, st, np.array(ids, int)


def twins(g, lab, st, ids):
    """For every mark: is there a near-identical one somewhere on the page?  -1 = cannot be compared (l, dots, joined words)"""
    ink = 1 - g.astype(np.float32) / 255; V, S, at = [], [], []
    for k, i in enumerate(ids):
        x, y, w, h = st[i, :4]
        if w < .2 * h or w > 2.2 * h: continue
        x0, y0 = max(x - 2, 0), max(y - 2, 0); q = lab[y0:y + h + 2, x0:x + w + 2]; m = cv2.dilate((q == i).astype(np.uint8), np.ones((3, 3))) * ~((q > 0) & (q != i))
        c = L.canon(ink[y0:y + h + 2, x0:x + w + 2], m.astype(np.float32))
        if c is not None: V.append(c[0]); S.append(c[1:]); at.append(k)
    out = np.full(len(ids), -1)
    if len(at) > 1: out[at] = L.distances(np.stack(V), np.array(S)).min(1) < TWIN
    return out


def regions(st, ids, t):
    """Marks inside printed regions: neighbours along the row, of about the same size, vote."""
    x, y, w, h = st[ids, :4].T.astype(float); cy = y + h / 2; printed = np.zeros(len(ids), bool); rate = np.zeros(len(ids))
    for k in range(len(ids)):
        near = (abs(cy - cy[k]) < .9 * max(h[k], 1)) & (abs(x + w / 2 - x[k] - w[k] / 2) < 14 * h[k]) & (h > .45 * h[k]) & (h < 2.2 * h[k]) & (t >= 0)
        if near.sum() < 4:                                                    # short rows ask the rows above and below too
            near = (abs(cy - cy[k]) < 3.2 * h[k]) & (abs(x + w / 2 - x[k] - w[k] / 2) < 14 * h[k]) & (h > .45 * h[k]) & (h < 2.2 * h[k]) & (t >= 0)
        rate[k] = t[near].mean() if near.sum() >= 4 else 0; printed[k] = near.sum() >= 4 and rate[k] >= REGION and t[near].sum() >= 3
    core = np.where(printed)[0]                                                # the ends of a printed row hold few twins: grow along the row, a short way, on the same base line
    for k in core[np.argsort(x[core])]:
        H = h[k]; reach = [(x[k], x[k] + w[k])]
        for _ in range(12):
            a, b = min(q[0] for q in reach), max(q[1] for q in reach)
            j = np.where(~printed & (abs(y + h - y[k] - h[k]) < .35 * H) & (h > .5 * H) & (h < 1.9 * H) & (x + w > a - 1.6 * H) & (x < b + 1.6 * H) & (abs(x - x[k]) < 14 * H))[0]
            if not len(j): break
            printed[j] = True; reach += [(x[q], x[q] + w[q]) for q in j]
    return printed, rate


def boxes(st, ids, printed):
    """One box per printed run, so that its dots, bars and joined letters go too."""
    left, out = set(np.where(printed)[0]), []
    x, y, w, h = st[ids, :4].T.astype(float)
    while left:
        run, todo = [], [left.pop()]
        while todo:
            k = todo.pop(); run.append(k); H = h[k]
            for j in [j for j in left if abs(y[j] + h[j] / 2 - y[k] - h[k] / 2) < .9 * max(H, h[j]) and max(x[j] - x[k] - w[k], x[k] - x[j] - w[j]) < 2.5 * max(H, h[j])]: left.discard(j); todo.append(j)
        H = np.median(h[run]); out.append((x[run].min() - H, y[run].min() - .3 * H, (x + w)[run].max() + H, (y + h)[run].max() + .3 * H))
    return out


def without(g, lab, st, box, H, extra=()):
    """The page without the marks in these boxes, levelled again, and how much of the ink (in width) those marks were.
    Levelled again, because pencil next to dark print is lost when both are measured by the print. Joined words count as ink too."""
    k = (st[:, 3] >= max(5, .4 * H)) & (np.arange(len(st)) > 0); x, y, w, h = st[:, :4].T.astype(float); q = np.zeros(len(st), bool); q[list(extra)] = True
    for x0, y0, x1, y1 in box: q |= (np.minimum(x + w, x1) - np.maximum(x, x0) > .7 * w) & (np.minimum(y + h, y1) - np.maximum(y, y0) > .7 * h)
    q[0] = False; clean = g.copy(); clean[cv2.dilate(q[lab].astype(np.uint8), np.ones((5, 5))) > 0] = 255; gone, again = w[q & k].sum(), L.even_ink(clean)
    if again is None: return clean, 1., q
    s2 = marks(again)[1]; left = s2[1:][s2[1:, 3] >= max(5, .4 * H), 2].sum(); return again, float(gone / max(gone + left, 1)), q


def both_sides(st, gone, H):
    """Do the marks left over have removed marks on both sides of them in their row?  The smaller of two shares: with one on the left,
    with one on the right. Print has rows of its own, or a column on one side (0); on a pasted page both kinds are mixed in the words."""
    k = np.where((st[:, 3] >= .4 * H) & (np.arange(len(st)) > 0))[0]; x, y, w, h = st[k, :4].T.astype(float); out, cy = gone[k], y + h / 2; left = np.where(~out)[0]
    if not len(left) or not out.any(): return 0.
    row = [(abs(cy - cy[i]) < .6 * max(H, h[i])) & out for i in left]
    return float(min(np.mean([(q & (x < x[i])).any() for q, i in zip(row, left)]), np.mean([(q & (x > x[i])).any() for q, i in zip(row, left)])))


def split_print(gray):
    """(levelled page, the same page without its printed text or None, facts)"""
    g = L.even_ink(gray)
    if g is None: return None, None, {}
    g = without_grid(g); a = estimate_skew_deg(binarize(g))
    if abs(a) >= .3: h, w = g.shape; g = cv2.warpAffine(g, cv2.getRotationMatrix2D((w / 2, h / 2), a, 1), (w, h), borderValue=255)
    lab, st, ids = marks(g)
    if len(ids) < LEAST: return g, None, {"printed_share": 0., "copied_area": 0.}
    t = twins(g, lab, st, ids); printed, rate = regions(st, ids, t); wide = printed | (rate >= .2)
    if not wide.any(): return g, None, {"printed_share": 0., "copied_area": 0.}
    H = float(np.median(st[ids[wide], 3])); area = lambda: without(g, lab, st, boxes(st, ids, wide), H, ids[wide])[1]          # only needed when the answer could be "copied"
    if not printed.any(): return g, None, {"printed_share": 0., "copied_area": area}
    clean, share, inside = without(g, lab, st, boxes(st, ids, printed), H, ids[printed]); rest = ~inside[ids] & (t >= 0)
    return g, clean, {"printed_share": share, "rest": int(rest.sum()), "rest_twins": float((t[rest] == 1).mean()) if rest.any() else 0., "copied_area": area, "other_ink": 1 - share, "both_sides": both_sides(st, inside, H)}


def page_numbers(gray, detail=False):
    g, clean, f = split_print(gray)
    if g is None: return None
    whole = clean is None
    twins_left = f.get("rest_twins", 0.) if f.get("rest", 0) >= LEAST else 0.                     # letters left over that still have a twin: rare in a hand
    pasted = twins_left > HAND or (twins_left > DOUBT and f["both_sides"] > MIXED); doubt = not pasted and twins_left > DOUBT
    if not whole and (pasted or (f["rest"] < LEAST and f["other_ink"] < OTHER)): whole = True      # copies everywhere: nothing here is a hand, so nothing is taken out
    r = L.page_numbers(g if whole else clean, detail=True, ready=True)
    if r is None: return None
    n, d = r; n.update(printed_share=0. if whole else f["printed_share"], letter_px=d["p"]["H"], whole_page=bool(whole), doubt=bool(doubt), twins_left=float(twins_left), both_sides=float(f.get("both_sides", 0.)), pasted=bool(pasted), copied_area=float(f["copied_area"]()) if whole and n["closest_quarter"] < L.LIMIT and callable(f["copied_area"]) else 0.)
    return (n, d) if detail else n


def kind(n):
    """"copied" needs near-exact copies in at least 70% of the page's ink, or 60% when the letters left over have
    twins too and stand between the copies. None also when it is unclear whether copies are print or pasted. Copies in a part of it only (a printed line that was not
    recognised) give None. "varies" is NOT evidence of a human writer; "copied" also covers a page printed or typed throughout."""
    if n is None or n["doubt"]: return None
    if n["closest_quarter"] >= L.LIMIT: return "varies"
    return "copied" if n["copied_area"] >= (.6 if n["twins_left"] > DOUBT and n["both_sides"] > MIXED else .7) else None


looks_copied = lambda n: None if kind(n) is None else kind(n) == "copied"  # noqa: E731  same name as in v18_letters.py
