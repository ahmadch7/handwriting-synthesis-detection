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
# Shared with inference, which must not need torch.
from .lines import CROP_W, normalize_text_height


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


def random_resolution(arr: np.ndarray, rng: random.Random, p: float, low: float = 0.4, high: float = 0.8) -> np.ndarray:
    """With probability p, shrink the line to 40-80% (low, high) and scale it back up, for BOTH classes.

    V3 lesson: VATr++ draws at 32 px and the font fakes are rendered blurred, so most
    fakes were softer than the (sharp, scanned) real lines and the detector learned
    "blurry = AI" - which then flagged blurry phone photos of real notes. Giving real
    lines the same random loss of resolution makes sharpness useless as evidence.
    """
    if p <= 0 or rng.random() >= p:
        return arr
    h, w = arr.shape
    f = rng.uniform(low, high)
    small = cv2.resize(arr, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def camera_capture(arr: np.ndarray, rng: random.Random, p: float) -> np.ndarray:
    """With probability p, pretend the line was printed, photographed and then run through
    the app's own binarisation - for BOTH classes.

    Why: in the app every photo is binarised before scoring, so the detector only ever
    sees crisp black-on-white lines at inference, while it was trained on grey scans.
    A simulated print-and-rephotograph test (scripts/sim_rephoto.py) showed that this
    gap roughly halves detection of printed fakes. Training on the same capture chain
    makes "looks like a binarised photo" useless as evidence either way.
    """
    if p <= 0 or rng.random() >= p:
        return arr
    from ..preprocess.pipeline import binarize, crop_to_ink, normalize_height  # lazy: avoid cycles
    big = cv2.resize(arr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)       # printed larger
    big = cv2.copyMakeBorder(big, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)     # paper around it
    img = cv2.GaussianBlur(big.astype(np.float32), (0, 0), rng.uniform(0.8, 1.8))   # defocus
    img = img * rng.uniform(0.82, 0.97) + np.random.default_rng(rng.randrange(1 << 30)).normal(0, 4, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    f = rng.uniform(0.55, 0.85)                                                        # phone resolution
    img = cv2.resize(img, (max(1, round(img.shape[1] * f)), max(1, round(img.shape[0] * f))), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(75, 92)])
    img = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    out = crop_to_ink(binarize(img))
    if out.size == 0 or (out < 128).mean() < 0.002:
        return arr
    out = normalize_height(out)
    # Faint pencil can vanish in the 0.6 ink threshold, leaving a stray mark that would be a
    # wrongly-labelled sample. Keep the original line when most of the ink was lost.
    from .lines import normalize_text_height
    ink_in = (normalize_text_height(arr) < 128).sum()
    ink_out = (normalize_text_height(out) < 128).sum()
    if ink_in == 0 or ink_out < 0.4 * ink_in:
        return arr
    return out


def camera_capture_grey(arr: np.ndarray, rng: random.Random, p: float) -> np.ndarray:
    """Like camera_capture, but the result stays GREY: the line is printed, photographed and
    then cut out the way preprocess_photo_grey does it (binarised only to find the ink,
    pixels taken from the illumination-flattened photo, paper-whitened). Applied to BOTH
    classes so capture conditions (blur, noise, JPEG, lighting) stop being evidence.
    No binarised pixels reach the model, so seams between pasted words are not exposed."""
    if p <= 0 or rng.random() >= p:
        return arr
    from ..generator.base import whiten_background
    from ..preprocess.pipeline import binarize, flatten_illumination, normalize_height
    big = cv2.resize(arr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    big = cv2.copyMakeBorder(big, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
    img = cv2.GaussianBlur(big.astype(np.float32), (0, 0), rng.uniform(0.8, 1.8))
    gx = np.linspace(rng.uniform(0.8, 0.95), rng.uniform(0.95, 1.05), img.shape[1])[None, :]
    img = img * gx * rng.uniform(0.82, 0.97) + np.random.default_rng(rng.randrange(1 << 30)).normal(0, 4, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    f = rng.uniform(0.55, 0.85)
    img = cv2.resize(img, (max(1, round(img.shape[1] * f)), max(1, round(img.shape[0] * f))), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(75, 92)])
    img = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    binary = binarize(img)
    ys, xs = np.where(binary < 128)
    if len(xs) < 20:
        return arr
    flat = (flatten_illumination(cv2.medianBlur(img, 3)) * 255).astype(np.uint8)
    y0, y1 = max(ys.min() - 4, 0), min(ys.max() + 5, img.shape[0])
    x0, x1 = max(xs.min() - 4, 0), min(xs.max() + 5, img.shape[1])
    return whiten_background(normalize_height(flat[y0:y1, x0:x1]))


class HandwritingDataset(Dataset):
    def __init__(self, samples, train: bool = True, height: int = 64, width: int = CROP_W,
                 normalize_height: bool = True, res_aug: float = 0.0, photo_aug: float = 0.0,
                 photo_grey_aug: float = 0.0):
        self.samples = samples
        self.train = train
        self.h, self.w = height, width
        self.normalize_height = normalize_height
        self.res_aug = res_aug
        self.photo_aug = photo_aug
        self.photo_grey_aug = photo_grey_aug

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
        if self.train:
            arr = camera_capture(arr, random, self.photo_aug)
            arr = camera_capture_grey(arr, random, self.photo_grey_aug)
        if self.normalize_height:
            arr = normalize_text_height(arr, height=self.h)
        if self.train:
            arr = random_stroke_width(arr, random)
            arr = random_resolution(arr, random, self.res_aug)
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
