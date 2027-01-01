"""Photo -> clean text-line images.

Research handwriting models (One-DM, the detector) are trained on IAM-style crops:
dark ink on white, tight bounding box, horizontal baseline, fixed height. A phone or
iPad photo has uneven lighting, a tilted page, and lots of empty paper. Every stage
here removes one of those differences, so the model sees what it was trained on.

All functions take and return uint8 numpy arrays (OpenCV convention):
grayscale, 0 = black ink, 255 = white paper.
"""

from __future__ import annotations

import cv2
import numpy as np

TARGET_HEIGHT = 64  # IAM line crops are commonly resized to 64 px tall


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


INK_THRESHOLD = 0.6  # fraction of local paper brightness; see binarize()


def flatten_illumination(gray: np.ndarray) -> np.ndarray:
    """Divide out the paper's brightness so shadows and gradients disappear.

    A morphological closing with a kernel much bigger than a pen stroke erases the
    ink and leaves only the paper -> that's the background estimate. ink / background
    gives ~1.0 for paper everywhere (lit or shadowed) and a low ratio for ink.
    Returns float32 in [0, 1].
    """
    k = max(31, (min(gray.shape) // 40) | 1)  # odd, scales with resolution
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    bg = cv2.medianBlur(bg, 21)
    return np.clip(gray.astype(np.float32) / np.maximum(bg, 1), 0, 1)


def remove_rules(ink: np.ndarray) -> np.ndarray:
    """Delete long straight horizontal/vertical runs: notebook rules, iPad grid, page edges.

    Morphological opening with a long thin kernel keeps only runs at least that long;
    handwriting strokes are much shorter, so subtracting the result removes the grid
    and leaves the writing. ink: uint8 mask, 1 = ink.
    """
    length = max(40, ink.shape[1] // 20)
    hor = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1)))
    ver = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, length)))
    out = ink.copy()
    out[(hor | ver) > 0] = 0
    return out


def drop_junk_components(ink: np.ndarray, min_area: int = 15) -> np.ndarray:
    """Remove specks and anything touching the image border.

    Border-touching blobs are almost never handwriting: they're the table, the page
    edge, the dark shadow strip outside the paper. Tiny blobs are JPEG/sensor noise
    and leftover grid-line dashes.
    """
    h, w = ink.shape
    _, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    x, y, bw, bh, area = st[:, 0], st[:, 1], st[:, 2], st[:, 3], st[:, 4]
    border = (x <= 2) | (y <= 2) | (x + bw >= w - 3) | (y + bh >= h - 3)
    keep = (area >= min_area) & ~border
    keep[0] = False  # label 0 is the background
    return keep[lab].astype(np.uint8)


def drop_binding_holes(ink: np.ndarray, min_count: int = 12) -> np.ndarray:
    """Remove a spiral-binding column (or punched holes) from the page margin.

    The holes are a vertical stack of small, similar blobs near the left/right edge.
    They put a little "ink" in every row, which hides the gaps the line splitter
    needs. Detect: many small components whose x-centres fall in the same narrow
    band within the outer 15% of the page. Bullet points also line up vertically,
    but a page rarely has 12+ of them in one 2.5%-wide band.
    """
    h, w = ink.shape
    n, lab, st, cent = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n <= 1:
        return ink
    cx = cent[1:, 0]
    small = (st[1:, 2] < 0.05 * w) & (st[1:, 3] < 0.05 * h)
    margin = (cx < 0.15 * w) | (cx > 0.85 * w)
    cand = small & margin
    band = np.floor(cx / (0.025 * w)).astype(int)
    drop = np.zeros(n, bool)
    for b in np.unique(band[cand]):
        near = cand & (np.abs(band - b) <= 1)
        if (cand & (band == b)).sum() >= min_count:
            drop[1:][near] = True
    out = ink.copy()
    out[drop[lab]] = 0
    return out


def find_holes(ink: np.ndarray, min_count: int = 8) -> list[tuple[float, float, float, float]]:
    """Boxes (x0, y0, x1, y1) of real binding or punched holes. ink: 1 = ink, 0 = paper.

    drop_binding_holes() only asks for 12 small marks near an edge, which the first and last letters of a full page
    are too. Holes made by a machine are also solid, of one size, on one straight line and evenly spaced:
      - a binding: at least min_count of them, over at least 30% of the page height;
      - a ring binder: 2 to 7 large round ones on one line, solid, well above letter size."""
    h, w = ink.shape
    n, lab, st, cen = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n < 3:
        return []
    bw, bh, cx, cy = st[:, 2].astype(float), st[:, 3].astype(float), cen[:, 0], cen[:, 1]
    margin = (cx < 0.15 * w) | (cx > 0.85 * w)
    ok = margin & (bw >= 6) & (bh >= 6) & (bw < 0.06 * w) & (bh < 0.06 * h) & (bw < 3.2 * bh) & (bh < 3.2 * bw)
    ok[0] = False
    solid, circle = np.zeros(n), np.zeros(n)
    for i in np.where(ok)[0]:
        x0, y0, ww, hh = st[i, :4]
        c = max(cv2.findContours((lab[y0:y0 + hh, x0:x0 + ww] == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
        hull = cv2.contourArea(cv2.convexHull(c))
        solid[i] = st[i, 4] / max(hull + len(c) / 2, 1)          # letters are thin strokes: well below 0.8
        circle[i] = st[i, 4] / (np.pi / 4 * ww * hh)
    cand = np.where(ok & (solid > 0.78))[0]
    letters = float(np.median(bh[1:][bh[1:] >= 8])) if (bh[1:] >= 8).any() else 0.0
    out = []
    for side in (cx[cand] < 0.5 * w, cx[cand] >= 0.5 * w):
        left = list(cand[side])
        while len(left) >= 2:
            best = []
            for i in left:                                        # all of the size of this one ...
                same = np.array([j for j in left if abs(bw[j] - bw[i]) <= 0.25 * bw[i] + 1 and abs(bh[j] - bh[i]) <= 0.25 * bh[i] + 1])
                if len(same) <= len(best) or len(same) < 2:
                    continue
                for j in same[abs(cy[same] - cy[i]) > 0.1 * h]:   # ... on a nearly upright line through it
                    k = (cx[j] - cx[i]) / (cy[j] - cy[i])
                    if abs(k) < 0.2:
                        on = same[abs(cx[same] - cx[i] - k * (cy[same] - cy[i])) < 0.2 * bw[i] + 1]
                        if len(on) > len(best):
                            best = on
            if len(best) < 2:
                break
            y = np.sort(cy[best])
            gap = np.diff(y)
            pitch = float(np.median(gap))
            steps = gap / pitch
            even = float(np.mean(abs(steps - np.maximum(np.round(steps), 1)) < 0.12))      # a missing hole is a gap of two steps
            big = float(np.median(bh[best])) > 1.25 * letters and float(np.median(circle[best])) > 0.85 and abs(np.median(bw[best] / bh[best]) - 1) < 0.2
            if (len(best) >= min_count and np.ptp(y) > 0.3 * h and even >= 0.8) or (2 <= len(best) <= 7 and big and np.ptp(y) > 0.2 * h):
                k, a = np.polyfit(cy[best], cx[best], 1)
                rx, ry = 0.7 * float(np.median(bw[best])) + 2, 0.7 * float(np.median(bh[best])) + 2
                ys = list(cy[best])
                if len(best) >= min_count:                        # holes that were torn or broke into pieces
                    ys += [y[i] + s * gap[i] / round(steps[i]) for i in range(len(gap)) for s in range(1, int(round(steps[i])))]
                    ys += [y[0] - pitch, y[-1] + pitch]
                out += [(a + k * v - rx, v - ry, a + k * v + rx, v + ry) for v in ys]
            left = [i for i in left if i not in set(best)]
    return out


def drop_real_holes(ink: np.ndarray) -> np.ndarray:
    """Remove the holes of find_holes(); every other mark at the page edge stays."""
    box = find_holes(ink)
    if not box:
        return ink
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    x, y, w, h = st[:, 0], st[:, 1], st[:, 2], st[:, 3]
    drop = np.zeros(n, bool)
    for x0, y0, x1, y1 in box:
        drop |= (np.minimum(x + w, x1) - np.maximum(x, x0) >= 0.8 * w) & (np.minimum(y + h, y1) - np.maximum(y, y0) >= 0.8 * h)
    drop[0] = False
    out = ink.copy()
    out[drop[lab]] = 0
    for x0, y0, x1, y1 in box:                # a hole that touches the writing: take out only its solid area
        cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2.8, (y1 - y0) / 2.8
        a, b, c, d = max(int(cx - rx), 0), int(cx + rx) + 1, max(int(cy - ry), 0), int(cy + ry) + 1
        if out[c:d, a:b].size and out[c:d, a:b].mean() > 0.6:
            out[max(c - 3, 0):d + 3, max(a - 3, 0):b + 3] = 0
    return out


def binarize(img: np.ndarray, real_holes: bool = False) -> np.ndarray:
    """Ink -> 0, paper -> 255.

    real_holes=True (for V18, off by default) uses drop_real_holes(), which keeps the letters at the page edges. V9 was
    tested with drop_binding_holes() and must keep it.

    Why not cv2.adaptiveThreshold: it marks anything locally darker than its
    neighbours as ink, which includes light-grey iPad grid lines and blue notebook
    rules. Every row then "has ink", the line splitter finds no gaps, and a whole
    page collapses into one line. Measured on real notes: after flattening, black ink
    sits below 0.1, blue ink ~0.35-0.45, grid lines 0.7-0.95. A fixed 0.6 cut keeps
    both ink colours and drops the grid; remove_rules mops up darker rules.
    """
    gray = cv2.medianBlur(to_gray(img), 3)  # kill sensor speckle, keep stroke edges
    ink = (flatten_illumination(gray) < INK_THRESHOLD).astype(np.uint8)
    ink = (drop_real_holes if real_holes else drop_binding_holes)(drop_junk_components(remove_rules(ink)))
    return np.where(ink > 0, 0, 255).astype(np.uint8)


def estimate_skew_deg(binary: np.ndarray, max_angle: float = 10.0, step: float = 0.5) -> float:
    """Find the rotation that makes text lines most horizontal (projection-profile search).

    For each candidate angle, rotate and sum ink per row. When lines are level, ink
    piles into a few rows separated by empty gaps -> high variance of the row sums.
    Tilted lines smear across rows -> low variance. Pick the angle with max variance.

    Replaces a minAreaRect estimate, which measured the rotation of the whole ink
    blob's bounding box and returned nonsense (-88, -60 deg) on pages with diagrams
    or text in only one corner.
    """
    ink = (binary < 128).astype(np.uint8) * 255
    if cv2.countNonZero(ink) < 50:
        return 0.0
    # Downscale: the search is 41 rotations, and 600 px wide is plenty to see lines.
    scale = min(1.0, 600 / ink.shape[1])
    small = cv2.resize(ink, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = small.shape
    best, best_score = 0.0, -1.0
    for angle in np.arange(-max_angle, max_angle + 1e-6, step):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        rows = cv2.warpAffine(small, m, (w, h)).sum(axis=1).astype(np.float64)
        score = rows.var()
        if score > best_score:
            best, best_score = float(angle), score
    return best


def deskew(binary: np.ndarray) -> np.ndarray:
    angle = estimate_skew_deg(binary)
    if abs(angle) < 0.3:
        return binary
    h, w = binary.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(binary, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=255)


def split_lines(binary: np.ndarray, min_gap: int = 3, min_height: int = 8) -> list[np.ndarray]:
    """Split a paragraph into text lines with a horizontal projection profile.

    Sum ink per row; rows with ~no ink are gaps between lines. Works when lines
    don't overlap. Descenders touching the next line's ascenders will merge two
    lines; fix later with a seam-carving splitter if your own writing does that.
    """
    ink_per_row = (binary < 128).sum(axis=1)
    threshold = max(1, int(0.01 * binary.shape[1]))  # ignore stray specks
    is_text = ink_per_row > threshold

    lines, start, gap = [], None, 0
    for y, t in enumerate(is_text):
        if t:
            if start is None:
                start = y
            gap = 0
        elif start is not None:
            gap += 1
            if gap >= min_gap:
                end = y - gap + 1
                if end - start >= min_height:
                    lines.append(binary[start:end])
                start, gap = None, 0
    if start is not None and len(is_text) - start >= min_height:
        lines.append(binary[start:])
    lines = [crop_to_ink(line) for line in lines]
    # Drop slivers: strips much shorter than a typical text line are leftover
    # rule-line fragments or shadow edges. Scaled to 64 px tall they'd become
    # absurdly wide images (aspect > 60:1) full of stretched noise.
    if lines:
        med_h = float(np.median([ln.shape[0] for ln in lines]))
        lines = [ln for ln in lines if ln.shape[0] >= 0.5 * med_h
                 and ln.shape[1] / ln.shape[0] < 60]
    return lines


def crop_to_ink(binary: np.ndarray, pad: int = 4) -> np.ndarray:
    ys, xs = np.where(binary < 128)
    if len(xs) == 0:
        return binary
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, binary.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, binary.shape[1])
    return binary[y0:y1, x0:x1]


def normalize_height(line: np.ndarray, height: int = TARGET_HEIGHT) -> np.ndarray:
    """Resize to fixed height, keep aspect ratio.

    Width varies with text length; the detector handles that with random crops,
    the generator with its own padding.
    """
    h, w = line.shape[:2]
    new_w = max(1, round(w * height / h))
    # INTER_AREA when shrinking avoids aliasing that would look like fake texture
    # to the detector.
    interp = cv2.INTER_AREA if h > height else cv2.INTER_CUBIC
    return cv2.resize(line, (new_w, height), interpolation=interp)


MIN_LINES = 4      # a page with fewer lines gets no verdict
MIN_RESCUE = 0.45  # set on 139 calibration pages V9 could not read: keeps 53 of 57 pages of notes, drops most signs and textures


def _sheet_edge(flat: np.ndarray, sheet: np.ndarray) -> bool:
    """Is there a real edge around this area? A shadow or a fold on a page that fills the picture has one on a side only."""
    k = np.ones((3, 3), np.uint8)
    h, w = sheet.shape
    ring = (sheet > 0) & (cv2.erode(sheet, k, borderType=cv2.BORDER_CONSTANT, borderValue=0) == 0)
    inner = np.zeros_like(ring)
    inner[4:h - 4, 4:w - 4] = True
    if (ring & inner).sum() < 0.6 * ring.sum():                  # most of its outline is the picture's own border
        return False
    f = flat.astype(np.float32)
    grey = cv2.morphologyEx(f, cv2.MORPH_GRADIENT, np.ones((7, 7), np.uint8))
    return float((grey[ring & inner] > 12).mean()) > 0.8


def find_paper(gray: np.ndarray) -> np.ndarray | None:
    """Where the sheet of paper lies in a photo: a small 0/1 mask, or None when it fills the picture or cannot be told.

    The writing is closed away, then the smooth area around the middle grows until it meets an edge. A sheet has an edge
    all around, light and shadow on it change slowly."""
    k = 320 / max(gray.shape)
    small = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    h, w = small.shape
    flat = cv2.medianBlur(cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), 5)
    for step in (4, 3, 2, 1):                                     # a sheet on a desk of nearly its own brightness needs small steps
        best = None
        for y, x in ((0.5, 0.5), (0.35, 0.5), (0.65, 0.5), (0.5, 0.35), (0.5, 0.65)):
            m = np.zeros((h + 2, w + 2), np.uint8)
            cv2.floodFill(flat.copy(), m, (int(x * w), int(y * h)), 0, step, step, 4 | (1 << 8) | cv2.FLOODFILL_MASK_ONLY)
            if best is None or m.sum() > best.sum():
                best = m
        m = cv2.morphologyEx(best[1:-1, 1:-1], cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))          # cut thin leaks along the grain
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        found = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        if not found:
            continue
        c = max(found, key=cv2.contourArea)
        hull = cv2.convexHull(c)
        area = cv2.contourArea(hull)
        if 0.42 * h * w < area < 0.97 * h * w and cv2.contourArea(c) > 0.93 * area:
            sheet = cv2.fillConvexPoly(np.zeros((h, w), np.uint8), hull, 1)
            if _sheet_edge(flat, sheet):
                return sheet
        if area <= 0.42 * h * w:
            break
    return None


def only_paper(gray: np.ndarray) -> np.ndarray:
    """The photo with everything around the sheet replaced by empty paper in the same light, so that a desk gives no lines."""
    m = find_paper(gray)
    if m is None:
        return gray
    h, w = m.shape
    inside = cv2.erode(m, np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=1)
    small = cv2.morphologyEx(cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(np.float32)
    near, weight = small * inside, inside.astype(np.float32)
    fill, have = np.zeros_like(near), np.zeros_like(near)
    for s in (3, 10, 40, 160):                                    # the paper's brightness, carried outwards
        a, b = cv2.GaussianBlur(near, (0, 0), s), cv2.GaussianBlur(weight, (0, 0), s)
        new = (have == 0) & (b > 0.02)
        fill[new], have[new] = a[new] / b[new], 1
    fill[have == 0] = float(np.median(small[inside > 0]))
    size = gray.shape[::-1]
    keep = cv2.resize(inside, size, interpolation=cv2.INTER_NEAREST) > 0
    return np.where(keep, gray, np.clip(cv2.resize(cv2.GaussianBlur(fill, (0, 0), 2), size), 0, 255).astype(np.uint8))


def level_ink(gray: np.ndarray) -> np.ndarray | None:
    """Same ink strength on every page: even out the light, then stretch until the page's darkest strokes are black.

    binarize() cuts at a fixed 60% of the paper brightness, so a page in faint ink or pencil loses its writing. None for a
    page with almost no ink or strokes too close to the paper to tell from noise."""
    flat = flatten_illumination(cv2.medianBlur(gray, 3))
    ink = flat[flat < 0.93]
    if len(ink) < 500:
        return None
    dark = float(np.percentile(ink, 10))
    return None if dark > 0.88 else (np.clip((flat - dark) / (1 - dark), 0, 1) * 255).astype(np.uint8)


PALE, PENCIL_AIM = 0.55, 0.30     # of the paper's brightness: where pale ink begins (0 of 120 ball-pen scans), and how dark it is made
FLAT_MARKS = 6                   # a strip with marks this many times as wide as high is ruling, see _ruling()


def darken_pale(gray: np.ndarray) -> np.ndarray | None:
    """Pencil and pale ink made darker, for a page on which everything written is pale. None for every other page.

    Real pencil has its darkest tenth at 0.52 to 0.66 of the paper's brightness, a ball pen under 0.55, and binarize() cuts at
    0.6: most of a pencil stroke falls away. Made only as dark as an ordinary pen (0.30, not black): black thickens
    the strokes and brings the ruling with it."""
    flat = flatten_illumination(cv2.medianBlur(gray, 3))
    ink = flat[flat < 0.93]
    if len(ink) < 500:
        return None
    dark = float(np.percentile(ink, 10))
    if dark <= PALE or dark > 0.88:
        return None
    return (np.clip(1 - (1 - flat) * (1 - PENCIL_AIM) / (1 - dark), 0, 1) * 255).astype(np.uint8)


def page_lines(img: np.ndarray, min_w: int = 96, rescue: bool = False, level: bool = False,
               real_holes: bool = False, paper: bool = False, where: dict | None = None, twin: np.ndarray | None = None,
               twins: dict | None = None, pale: bool = False) -> list[np.ndarray]:
    """Lines of a page for the page model: grey pixels, without slivers and tiny fragments.

    rescue=True (V10) tries again with rescue_lines() when fewer than 4 lines are found, or when the page is tilted
    as far as the normal path can level it (10 degrees): beyond that its "lines" are slices across several rows.
    All other pages give exactly the same crops with and without it.

    level=True (V18, off by default) tries level_ink() last, on a page where nothing else found 4 lines. Pages that
    already had 4 lines are not touched, so their score cannot change.

    pale=True (V18, off by default) looks again on a page of pencil or pale ink with fewer than 4 lines, see darken_pale().
    It does not touch any other page.

    real_holes=True (V18, off by default): see binarize(). It changes the lines of most full pages.

    paper=True (V18, off by default): look for lines on the sheet of paper only, see only_paper().

    where: an empty dict to be told where each line lies: where[id(line)] = (x, y, width, height) on the levelled page.

    twin, twins: a second picture of the same page and an empty dict. twins[id(line)] = the same place cut from the twin, the same
    size. The lines are looked for on img only. For training on a page against its own copy; not with level or paper."""
    if twin is not None:
        if level or pale or paper or twins is None or twin.shape != to_gray(img).shape:
            raise ValueError("twin needs a dict for twins, a grey page of the same size, and neither level nor paper")
    if paper:
        img = only_paper(to_gray(img))
    lines, angle = _grey_lines(img, drop_slivers=True, real_holes=real_holes, where=where, twin=twin, twins=twins)
    lines = [ln for ln in lines if ln.shape[1] >= min_w]
    if rescue and (len(lines) < MIN_LINES or abs(angle) >= 9.5):
        found = [(ln, box) for ln, box in rescue_lines(to_gray(img), real_holes=real_holes, twin=twin, twins=twins) if ln.shape[1] >= min_w]
        more = [ln for ln, _ in found]
        if where is not None:
            where.update({id(ln): box[:4] for ln, box in found})
        if len(more) >= MIN_LINES:
            return more
    pencil = darken_pale(to_gray(img)) if pale and len(lines) < MIN_LINES else None
    for even in (pencil, level_ink(to_gray(img)) if level and len(lines) < MIN_LINES else None):
        if even is None:
            continue
        found, tilt = _grey_lines(even, drop_slivers=True, real_holes=real_holes, where=where)
        if even is pencil:
            found = [ln for ln in found if not _ruling(ln)]
        more = [ln for ln in found if ln.shape[1] >= min_w and _pen_marks(ln)]
        # Without ink on the page, levelling makes a desk or paper grain black. Then few strips look like pen marks.
        if len(more) >= max(MIN_LINES, 0.7 * len(found)) and abs(tilt) < 9.5:
            return more
    return lines


def _skew(ink: np.ndarray, angles) -> tuple[float, float]:
    """(angle, sharpness of the row profile) for the best angle; ink 0/1, already small."""
    h, w = ink.shape
    d = int(np.hypot(h, w)) + 2
    best = (0.0, -1.0)
    for a in angles:
        m = cv2.getRotationMatrix2D((w / 2, h / 2), float(a), 1.0)
        m[0, 2] += d / 2 - w / 2
        m[1, 2] += d / 2 - h / 2
        p = cv2.warpAffine(ink * 255, m, (d, d)).sum(axis=1).astype(np.float64)
        v = float((np.diff(p) ** 2).sum())      # steep edges between text rows and gaps
        if v > best[1]:
            best = (float(a), v)
    return best


def _valley_spans(rows: np.ndarray) -> tuple[list[tuple[int, int]], float]:
    """Text rows of a crowded page: cut at the valleys of the ink profile instead of at empty rows.

    Also returns how deep the valleys are (1 = empty rows between lines, 0 = no line structure at all)."""
    n = len(rows)
    p = np.convolve(rows, np.ones(5) / 5, "same")
    if n < 60 or p.max() <= 0:
        return [], 0.0
    q = p - p.mean()
    ac = np.correlate(q, q, "full")[n - 1:]                    # the line pitch repeats: first strong peak
    k = [i for i in range(14, max(15, n // 4)) if ac[i] >= ac[i - 1] and ac[i] >= ac[i + 1] and ac[i] > 0.12 * ac[0]]
    if not k:
        return [], 0.0
    pitch = k[0]
    g = cv2.GaussianBlur(p.reshape(-1, 1).astype(np.float32), (1, max(3, int(pitch * 0.25)) | 1), 0).ravel()
    r = max(3, int(pitch * 0.4))
    top = 0.25 * np.percentile(g, 95)
    peaks = [y for y in range(n) if g[y] > top and g[y] == g[max(0, y - r):y + r + 1].max()]
    peaks = [y for i, y in enumerate(peaks) if i == 0 or y - peaks[i - 1] > r]
    if len(peaks) < 2:
        return [], 0.0
    cuts = [a + int(np.argmin(g[a:b])) for a, b in zip(peaks, peaks[1:])]
    depth = float(np.median([1 - g[c] / min(g[a], g[b]) for c, a, b in zip(cuts, peaks, peaks[1:])]))
    half = int(0.75 * pitch)
    edges = [max(0, peaks[0] - half), *cuts, min(n, peaks[-1] + half)]
    return [(max(a, y - pitch), min(b, y + pitch)) for a, b, y in zip(edges, edges[1:], peaks)], depth


def _texty(ink: np.ndarray, heights: np.ndarray) -> bool:
    """Does this strip look like writing: enough pen marks about as tall as letters, not grain or a solid blob."""
    h, w = ink.shape
    cover = float(ink.mean())
    if h < 12 or not 2.5 <= w / h < 60 or not 0.02 <= cover <= 0.40:
        return False
    tall = heights[ink > 0]                      # for each ink pixel, the height of the mark it belongs to
    return float((tall >= 0.25 * h).mean()) > 0.6 and float((tall > 2.5 * h).mean()) < 0.35


def _pen_marks(line: np.ndarray) -> bool:
    """_texty() for a finished 64 px line."""
    ink = (line < 150).astype(np.uint8)
    _, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    return _texty(ink, st[:, 3][lab])


def _ruling(line: np.ndarray) -> bool:
    """A strip of ruling and not of writing: its marks are on average (by area) more than 6 times as wide as high."""
    _, _, st, _ = cv2.connectedComponentsWithStats((line < 150).astype(np.uint8), connectivity=8)
    return len(st) > 1 and float(np.average(st[1:, 2] / st[1:, 3], weights=st[1:, 4])) > FLAT_MARKS


def rescue_lines(gray: np.ndarray, max_side: int = 2200, real_holes: bool = False, twin: np.ndarray | None = None, twins: dict | None = None) -> list[tuple[np.ndarray, tuple]]:
    """Second try for pages the normal path cannot read: faint pencil, crowded or tilted lines, strong ruling.

    Tries three ink cuts and two directions (about level, about sideways). For each: find the tilt, level the
    GREY page, find the ink again (ruled lines are now level, so they can be removed), split at the valleys of
    the row profile and keep strips that look like writing on the bright sheet. The attempt with the deepest
    valleys and the most ink inside its lines wins; no clear line structure means no lines. Returns [(64 px line, box)]."""
    from ..generator.base import whiten_background
    k = max_side / max(gray.shape)
    if k < 1:
        size = (max(1, round(gray.shape[1] * k)), max(1, round(gray.shape[0] * k)))
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        twin = None if twin is None else cv2.resize(twin, size, interpolation=cv2.INTER_AREA)
    h, w = gray.shape
    if min(h, w) < 60:
        return []
    blur = cv2.medianBlur(gray, 3)
    flat = (flatten_illumination(blur) * 255).astype(np.uint8)
    other = None if twin is None else (flatten_illumination(cv2.medianBlur(twin, 3)) * 255).astype(np.uint8)
    # The sheet is the bright part: tables, keyboards and shadows outside it are not read.
    light = cv2.GaussianBlur(cv2.morphologyEx(cv2.resize(gray, (200, 200), interpolation=cv2.INTER_AREA),
                                              cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)), (0, 0), 3)
    sheet = cv2.resize((light > 0.6 * np.percentile(light, 90)).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    best, best_score, sideways = [], 0.0, False
    for cut in (0.6, 0.75, 0.87):
        ink = drop_junk_components(remove_rules(((flat < cut * 255) & (sheet > 0)).astype(np.uint8)))
        if ink.sum() < 200:
            continue
        z = min(1.0, 500 / max(h, w))
        small = (cv2.resize(ink * 255, None, fx=z, fy=z, interpolation=cv2.INTER_AREA) > 60).astype(np.uint8)
        for lo, prior in ((-45, 1.0), (45, 0.6)):        # sideways text must be clearly better
            a, _ = _skew(small, range(lo, lo + 91, 3))
            a, _ = _skew(small, np.arange(a - 3, a + 3.1, 0.5))
            m = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
            c, n = abs(m[0, 0]), abs(m[0, 1])
            W, H = int(h * n + w * c), int(h * c + w * n)
            m[0, 2] += W / 2 - w / 2
            m[1, 2] += H / 2 - h / 2
            f8 = cv2.warpAffine(flat, m, (W, H), flags=cv2.INTER_LINEAR, borderValue=255)
            on = cv2.warpAffine(sheet, m, (W, H), flags=cv2.INTER_NEAREST, borderValue=0)
            ink2 = (drop_real_holes if real_holes else drop_binding_holes)(drop_junk_components(remove_rules(((f8 < cut * 255) & (on > 0)).astype(np.uint8))))
            spans, depth = _valley_spans(ink2.sum(axis=1).astype(np.float64))
            if depth < 0.4:
                continue
            _, lab, st, _ = cv2.connectedComponentsWithStats(ink2, connectivity=8)
            tall = st[:, 3][lab]
            cand = []
            for y0, y1 in spans:
                ys, xs = np.where(ink2[y0:y1] > 0)
                if len(xs) < 40:
                    continue
                x0, x1 = (int(q) for q in np.percentile(xs, (0.5, 99.5)))
                t, e = max(y0 + int(ys.min()) - 4, 0), min(y0 + int(ys.max()) + 5, H)
                x0, x1 = max(x0 - 6, 0), min(x1 + 7, W)
                if _texty(ink2[t:e, x0:x1], tall[t:e, x0:x1]):
                    cand.append((e - t, (x0, t, x1 - x0, e - t), f8[t:e, x0:x1]))
            if not cand:
                continue
            med = float(np.median([q[0] for q in cand]))
            cand = [q for q in cand if 0.5 * med <= q[0] <= 1.8 * med]
            if not cand:                     # two strips of very different height: neither is near the median
                continue
            # half of the rows must be writing, or it is a picture that happens to have a few stripes
            inside = sum(int(ink2[b[1]:b[1] + b[3], b[0]:b[0] + b[2]].sum()) for _, b, _ in cand) / max(int(ink2.sum()), 1)
            dark = np.concatenate([f8[b[1]:b[1] + b[3], b[0]:b[0] + b[2]][ink2[b[1]:b[1] + b[3], b[0]:b[0] + b[2]] > 0] for _, b, _ in cand])
            pen = np.percentile(dark, 10) < (cut - 0.13) * 255          # paper grain is only just darker than paper
            overlap = sum(b[3] for _, b, _ in cand) > 1.6 * (max(b[1] + b[3] for _, b, _ in cand) - min(b[1] for _, b, _ in cand))
            score = depth ** 2 * min(inside, 1.0) * prior if len(cand) >= 0.5 * len(spans) and pen and not overlap else 0.0
            if score > max(MIN_RESCUE, best_score * (1.0 if cut == 0.6 else 1.15)):      # a looser ink cut must earn its place
                best, best_score, sideways = [(whiten_background(normalize_height(im)), (*box, a, f8.shape, score)) for _, box, im in cand], score, lo > 0
                if other is not None:
                    o8 = cv2.warpAffine(other, m, (W, H), flags=cv2.INTER_LINEAR, borderValue=255)
                    twins.update({id(ln): whiten_background(normalize_height(o8[b[1]:b[1] + b[3], b[0]:b[0] + b[2]])) for ln, b in best})
    # Text running up or down the picture: which way is up is unknown, and the model never saw upside-down lines.
    return [] if sideways else best


def preprocess_photo(img: np.ndarray) -> list[np.ndarray]:
    """Full pipeline: raw photo -> list of normalized line images."""
    binary = deskew(binarize(img))
    return [normalize_height(line) for line in split_lines(binary)]


def preprocess_photo_grey(img: np.ndarray, drop_slivers: bool = False) -> list[np.ndarray]:
    """Same line finding as preprocess_photo, but return GREY line crops.

    Binarising throws away the fine stroke texture the detector relies on: in a real
    print-and-photograph test every printed fake scored as human once binarised, while the
    grey pixels of the same lines still separated real from fake (AUC 0.96). Here the
    binarised page is only used to find the lines; each crop is taken from the
    illumination-flattened grey page and paper-whitened, like the training lines.
    """
    return _grey_lines(img, drop_slivers)[0]


def _grey_lines(img: np.ndarray, drop_slivers: bool = False, real_holes: bool = False,
                where: dict | None = None, twin: np.ndarray | None = None, twins: dict | None = None) -> tuple[list[np.ndarray], float]:
    """preprocess_photo_grey, plus the angle the page was levelled by."""
    from ..generator.base import whiten_background  # lazy: avoid import cycles
    gray = to_gray(img)
    binary = binarize(img, real_holes)
    angle = estimate_skew_deg(binary)
    h, w = gray.shape
    flat = (flatten_illumination(cv2.medianBlur(gray, 3)) * 255).astype(np.uint8)
    other = None if twin is None else (flatten_illumination(cv2.medianBlur(twin, 3)) * 255).astype(np.uint8)
    if abs(angle) >= 0.3:
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        if other is not None:
            other = cv2.warpAffine(other, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
        binary = cv2.warpAffine(binary, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=255)
        flat = cv2.warpAffine(flat, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
    is_text = (binary < 128).sum(axis=1) > max(1, int(0.01 * w))
    spans, start, gap = [], None, 0
    for y, t in enumerate(is_text):
        if t:
            start = y if start is None else start
            gap = 0
        elif start is not None:
            gap += 1
            if gap >= 3:
                end = y - gap + 1
                if end - start >= 8:
                    spans.append((start, end))
                start, gap = None, 0
    if start is not None and h - start >= 8:
        spans.append((start, h))
    out, heights = [], []
    for a, b in spans:
        ys, xs = np.where(binary[a:b] < 128)
        if not len(xs):
            continue
        y0, y1 = max(a + ys.min() - 4, 0), min(a + ys.max() + 5, h)
        x0, x1 = max(xs.min() - 4, 0), min(xs.max() + 5, w)
        out.append(whiten_background(normalize_height(flat[y0:y1, x0:x1])))
        heights.append(y1 - y0)
        if where is not None:
            where[id(out[-1])] = (int(x0), int(y0), int(x1 - x0), int(y1 - y0))
        if other is not None:
            twins[id(out[-1])] = whiten_background(normalize_height(other[y0:y1, x0:x1]))
    # Unlike split_lines, strips much shorter than the median line are kept by default: the grey-mode
    # numbers up to V7 were measured that way. V8 drops them (rule fragments, underlines, page numbers).
    if drop_slivers and out:
        out = [o for o, k in zip(out, heights) if k >= 0.5 * float(np.median(heights))]
    return [o for o in out if o.shape[1] / o.shape[0] < 60], angle
