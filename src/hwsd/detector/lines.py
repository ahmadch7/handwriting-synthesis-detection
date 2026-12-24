"""Line-image helpers shared by training and inference.

Kept free of torch on purpose: the installed detector (pip / Claude skill) runs on
onnxruntime alone, and importing this module must not pull in PyTorch.
"""

from __future__ import annotations

import cv2
import numpy as np

CROP_W = 256  # fixed width crop; height is already 64 from preprocessing


def on_white_paper(arr: np.ndarray) -> bool:
    """True for a clean digital line (paper is pure white), False for a photo or scan with grey paper.

    The shipped model learned lines on whitened paper. On photos and scans of ONE real line, cropped the way a
    person would crop it, it flagged 98 of 5,675 real lines, among them 44 of 798 from students' exam essays.
    With this check 2 remain, and no AI test line is lost (scripts/line_crop_check.py)."""
    return bool((normalize_text_height(arr) >= 254).mean() >= 0.25)


def normalize_text_height(arr: np.ndarray, pad: int = 4, height: int = 64) -> np.ndarray:
    """Crop to the rows that contain ink, then rescale to a fixed height.

    Found by scripts/shortcut_check.py on the M3 data: One-DM words fill more of the
    64 px height than IAM lines do (ink in 92% vs 86% of rows), so "how much of the
    image is text" separated the classes by itself. Applied identically to real and
    fake, this cut the 8-statistic baseline's AUC from 0.96 to ~0.89.
    """
    rows = np.where((arr < 160).any(axis=1))[0]
    if rows.size == 0:   # very pale ink: keep every row, but still return the promised height
        y0, y1 = 0, arr.shape[0]
    else:
        y0, y1 = max(rows[0] - pad, 0), min(rows[-1] + pad + 1, arr.shape[0])
    c = arr[y0:y1]
    w = max(1, round(c.shape[1] * height / c.shape[0]))
    return cv2.resize(c, (w, height), interpolation=cv2.INTER_AREA)
