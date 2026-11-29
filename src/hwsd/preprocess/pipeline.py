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


def binarize(gray: np.ndarray) -> np.ndarray:
    """Ink -> 0, paper -> 255.

    Adaptive (local) threshold instead of a single global one: phone photos have a
    lighting gradient across the page, so one global cutoff would turn the dark corner
    entirely black. blockSize must be larger than a stroke width but smaller than a
    letter gap; 31 px works for typical 12 MP photos of lined paper.
    """
    gray = to_gray(gray)
    # Median blur kills salt-and-pepper sensor noise without smearing stroke edges
    # the way a Gaussian would. Stroke edges carry style info, so keep them sharp.
    blurred = cv2.medianBlur(gray, 3)
    return cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
    )


def estimate_skew_deg(binary: np.ndarray) -> float:
    """Estimate page rotation from the minimum-area rectangle around all ink pixels.

    Good enough for single paragraphs. For multi-column pages switch to a Hough
    transform or projection-profile search.
    """
    ys, xs = np.where(binary < 128)
    if len(xs) < 50:  # basically blank image, nothing to measure
        return 0.0
    pts = np.column_stack([xs, ys]).astype(np.float32)
    (_, _), (w, h), angle = cv2.minAreaRect(pts)
    # OpenCV's angle convention changed across versions; normalise to the small
    # rotation that makes the long side horizontal.
    if w < h:
        angle = angle - 90
    if angle < -45:
        angle += 90
    elif angle > 45:
        angle -= 90
    return float(angle)


def deskew(binary: np.ndarray, max_angle: float = 15.0) -> np.ndarray:
    angle = estimate_skew_deg(binary)
    # A large estimate usually means the estimate is wrong (e.g. a doodle in the
    # margin), not that the page is tilted 40 degrees. Refuse rather than mangle.
    if abs(angle) < 0.3 or abs(angle) > max_angle:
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
    return [crop_to_ink(line) for line in lines]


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


def preprocess_photo(img: np.ndarray) -> list[np.ndarray]:
    """Full pipeline: raw photo -> list of normalized line images."""
    binary = deskew(binarize(img))
    return [normalize_height(line) for line in split_lines(binary)]
