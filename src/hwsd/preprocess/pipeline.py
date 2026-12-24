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


def binarize(img: np.ndarray) -> np.ndarray:
    """Ink -> 0, paper -> 255.

    Why not cv2.adaptiveThreshold: it marks anything locally darker than its
    neighbours as ink, which includes light-grey iPad grid lines and blue notebook
    rules. Every row then "has ink", the line splitter finds no gaps, and a whole
    page collapses into one line. Measured on real notes: after flattening, black ink
    sits below 0.1, blue ink ~0.35-0.45, grid lines 0.7-0.95. A fixed 0.6 cut keeps
    both ink colours and drops the grid; remove_rules mops up darker rules.
    """
    gray = cv2.medianBlur(to_gray(img), 3)  # kill sensor speckle, keep stroke edges
    ink = (flatten_illumination(gray) < INK_THRESHOLD).astype(np.uint8)
    ink = drop_binding_holes(drop_junk_components(remove_rules(ink)))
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


def page_lines(img: np.ndarray, min_w: int = 96) -> list[np.ndarray]:
    """Lines of a page for the page model (V8, V9): grey pixels, without slivers and tiny fragments."""
    return [ln for ln in preprocess_photo_grey(img, drop_slivers=True) if ln.shape[1] >= min_w]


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
    from ..generator.base import whiten_background  # lazy: avoid import cycles
    gray = to_gray(img)
    binary = binarize(img)
    angle = estimate_skew_deg(binary)
    h, w = gray.shape
    flat = (flatten_illumination(cv2.medianBlur(gray, 3)) * 255).astype(np.uint8)
    if abs(angle) >= 0.3:
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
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
    # Unlike split_lines, strips much shorter than the median line are kept by default: the grey-mode
    # numbers up to V7 were measured that way. V8 drops them (rule fragments, underlines, page numbers).
    if drop_slivers and out:
        out = [o for o, k in zip(out, heights) if k >= 0.5 * float(np.median(heights))]
    return [o for o in out if o.shape[1] / o.shape[0] < 60]
