"""Dataset of line images labelled real (0) or synthetic (1).

Expected layout:
    data/real/<writer_id>/*.png
    data/fake/<writer_id>/*.png

Writer folders matter. Splitting train/test by random image leaks the same writer
into both sides, and the detector learns "who wrote this" instead of "was this
generated". Use `split_by_writer` so the test set has writers never seen in training.
"""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
CROP_W = 256  # fixed width crop; height is already 64 from preprocessing


def collect_samples(root: str | Path) -> list[tuple[Path, int, str]]:
    """Return (path, label, writer_id) for every image under real/ and fake/."""
    root = Path(root)
    samples = []
    for label, sub in ((0, "real"), (1, "fake")):
        for p in sorted((root / sub).rglob("*")):
            if p.suffix.lower() in IMG_EXTS:
                writer = p.parent.name if p.parent != root / sub else "unknown"
                samples.append((p, label, writer))
    return samples


def collect_presplit(root: str | Path, split: str) -> list[tuple[Path, int, str]]:
    """M3 layout: root/<split>/{real,fake}/*.png. The split folders already keep
    writers apart (IAM's writer-independent split), so no re-splitting here."""
    d = Path(root) / split
    samples = []
    for label, sub in ((0, "real"), (1, "fake")):
        for p in sorted((d / sub).glob("*")):
            if p.suffix.lower() in IMG_EXTS:
                samples.append((p, label, split))
    return samples


def split_by_writer(samples, test_frac: float = 0.2, seed: int = 0):
    writers = sorted({w for _, _, w in samples})
    rng = random.Random(seed)
    rng.shuffle(writers)
    n_test = max(1, int(len(writers) * test_frac))
    test_writers = set(writers[:n_test])
    train = [s for s in samples if s[2] not in test_writers]
    test = [s for s in samples if s[2] in test_writers]
    return train, test


def normalize_text_height(arr: np.ndarray, pad: int = 4, height: int = 64) -> np.ndarray:
    """Crop to the rows that contain ink, then rescale to a fixed height.

    Found by scripts/shortcut_check.py on the M3 data: One-DM words fill more of the
    64 px height than IAM lines do (ink in 92% vs 86% of rows), so "how much of the
    image is text" separated the classes by itself. Applied identically to real and
    fake, this cut the 8-statistic baseline's AUC from 0.96 to ~0.89.
    """
    rows = np.where((arr < 160).any(axis=1))[0]
    if rows.size == 0:
        return arr
    y0, y1 = max(rows[0] - pad, 0), min(rows[-1] + pad + 1, arr.shape[0])
    c = arr[y0:y1]
    w = max(1, round(c.shape[1] * height / c.shape[0]))
    return cv2.resize(c, (w, height), interpolation=cv2.INTER_AREA)


def random_stroke_width(arr: np.ndarray, rng: random.Random) -> np.ndarray:
    """Randomly thicken or thin the ink by ~1 px, for BOTH classes.

    One-DM draws heavier strokes than most IAM writers (ink 6.9% vs 4.9% of pixels).
    Left alone, the detector can learn "thick pen = fake", which would wrongly flag
    real people who write heavily. Randomising stroke weight makes it useless as a
    cue, so the model has to find generator texture instead.
    Ink is dark: erode() grows dark regions (thicker), dilate() shrinks them (thinner).
    """
    r = rng.random()
    k = np.ones((2, 2), np.uint8)
    if r < 0.33:
        return cv2.erode(arr, k)
    if r < 0.66:
        return cv2.dilate(arr, k)
    return arr


class HandwritingDataset(Dataset):
    def __init__(self, samples, train: bool = True, height: int = 64, width: int = CROP_W,
                 normalize_height: bool = True):
        self.samples = samples
        self.train = train
        self.h, self.w = height, width
        self.normalize_height = normalize_height

    def __len__(self) -> int:
        return len(self.samples)

    def _fit(self, arr: np.ndarray) -> np.ndarray:
        """Resize to height, then crop or pad width to a fixed size."""
        h, w = arr.shape
        if h != self.h:
            new_w = max(1, round(w * self.h / h))
            arr = np.asarray(Image.fromarray(arr).resize((new_w, self.h), Image.BICUBIC))
            w = new_w
        if w >= self.w:
            # Random crop in training = free augmentation; centre crop at test time
            # so evaluation is deterministic.
            x0 = random.randint(0, w - self.w) if self.train else (w - self.w) // 2
            return arr[:, x0 : x0 + self.w]
        pad = np.full((self.h, self.w - w), 255, dtype=arr.dtype)
        return np.concatenate([arr, pad], axis=1)

    def __getitem__(self, idx):
        path, label, _ = self.samples[idx]
        arr = np.asarray(Image.open(path).convert("L"))
        if self.normalize_height:
            arr = normalize_text_height(arr, height=self.h)
        if self.train:
            arr = random_stroke_width(arr, random)
        arr = self._fit(arr)
        x = torch.from_numpy(arr.copy()).float().div(255.0).unsqueeze(0)  # (1, H, W)
        if self.train:
            x = self._augment(x)
        return x, torch.tensor(float(label))

    @staticmethod
    def _augment(x: torch.Tensor) -> torch.Tensor:
        # Brightness/contrast jitter and mild noise simulate different scanners and
        # phone cameras. Deliberately NO blur here: blur erases the high-frequency
        # artifacts that separate diffusion output from real ink, and those are
        # exactly what we want the model to learn.
        if random.random() < 0.5:
            x = (x - 0.5) * random.uniform(0.8, 1.2) + 0.5 + random.uniform(-0.1, 0.1)
        if random.random() < 0.3:
            x = x + torch.randn_like(x) * 0.02
        return x.clamp(0, 1)
