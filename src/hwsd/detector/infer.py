"""Run the trained detector on a handwriting image and explain the decision.

Two models, one job each (since 0.5.0):
  - a page or photo: page_lines() cuts grey lines, the page model (V9) scores them, the page score is the
    mean. It needs at least 4 lines. This is the first model that passed the pre-set rule for pages:
    0 of 2,478 real test pages flagged. In two blind internet tests it caught only 5 of 148 AI images.
  - one clean digital line: the line model (V1), as before.
Every line: text-height normalisation -> 256-px windows with 50% overlap -> P(synthetic) per window -> mean.
A custom checkpoint, or mode="binary", keeps the old behaviour (V1 on black-and-white pages).

Two backends, same numbers:
  - .onnx (default when installed with pip / the Claude skill): onnxruntime only,
    no PyTorch. The graph returns the logit and the CAM (see scripts/export_onnx.py).
  - .pt (in the training environment): PyTorch with Grad-CAM hooks.

Grad-CAM: for each window, weight the last conv block's feature maps by the gradient
of the "synthetic" logit, keep the positive part, upsample to the window. Overlapping
windows are averaged into one heatmap per line. Bright = the regions that pushed the
score toward "AI-generated".
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..preprocess import page_lines, preprocess_photo
from .lines import CROP_W, normalize_text_height, on_white_paper, page_sharpness

# Locally trained checkpoint first (working in the repo with torch installed), then the
# ONNX weights shipped inside the package (pip install / the Claude skill).
_PKG_WEIGHTS = Path(__file__).resolve().parent.parent / "weights"
DEFAULT_CKPTS = [("checkpoints/detector_mix.pt", "outputs/m5/mix_metrics.json"),
                 (str(_PKG_WEIGHTS / "detector_mix.onnx"), str(_PKG_WEIGHTS / "detector_mix.json")),
                 ("checkpoints/detector.pt", "outputs/m4/metrics.json")]


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


@dataclass
class LineResult:
    image: np.ndarray      # normalised 64 px line
    score: float           # mean P(synthetic) over windows
    heatmap: np.ndarray    # float32 [0,1], same shape as image


@dataclass
class Verdict:
    score: float | None    # None when no handwriting was found
    threshold: float
    lines: list[LineResult]
    path: str = "line"     # "line": scored as given; "page": the page model on grey lines;
                           # "page-short": fewer than 4 lines, no verdict;
                           # "page-blurred": strokes too soft for the page model, no verdict;
                           # "line-photo": a photo of one line, which the model must not judge;
                           # "page-binary", "page-grey": older ways to score a page

    @property
    def label(self) -> str:
        """Never says "human": a low score is not evidence that a person wrote something.
        On pages there is no "inconclusive" band: a real page may score up to the threshold."""
        if self.path == "line-photo":
            return "Can't judge a photo of one line"
        if self.path == "page-short":
            return "Too little handwriting to judge"
        if self.path == "page-blurred":
            return "Too blurred to judge"
        if self.score is None:
            return "No handwriting found"
        if self.score >= self.threshold:
            return "Likely AI-generated"
        if self.path != "page" and self.score >= self.threshold / 2:
            return "Inconclusive"
        return "No AI signs found" if self.path == "line" else "No evidence either way"

    @property
    def note(self) -> str:
        if self.path == "page":
            return ("Scored as a full page. 0 of 2,478 real test pages were flagged. The model knows only some AI "
                    "tools: it caught 5 of 148 AI images in two blind internet tests and none made with ChatGPT or Gemini "
                    "image models, so a low score says nothing about who wrote it.")
        if self.path == "page-blurred":
            return ("The strokes are not sharp enough. On blurred pictures the model wrongly flagged real writers, so it gives "
                    "no verdict. This is not a hint in either direction. Take a sharper photo in good light, or use the original file.")
        if self.path == "page-short":
            return "A page needs at least 4 lines of handwriting for a verdict."
        if self.path == "page-binary":
            return ("Scored as a black-and-white page. This path catches almost no AI handwriting "
                    "(0 of 800 test lines), so a low score says nothing about who wrote it.")
        if self.path == "line-photo":
            return ("The paper is not pure white, so this is a photo or scan of a single line. On such images the "
                    "model wrongly flagged 98 of 5,675 real lines, so it gives no verdict. Use the original digital file.")
        if self.path == "page-grey":
            return "Experimental grey scoring: the bundled threshold was not calibrated for it."
        return ("Scored as a single line image. On clean lines from unseen generators 74-80% (fonts), "
                "70-77% (CONSTANT) and 5-14% (VATr++) were caught, so a low score is not proof of a human writer.")


def as_uint8(img: np.ndarray) -> np.ndarray:
    """Any image OpenCV or PIL can hand over -> uint8 grey or BGR, transparent areas on white."""
    img = np.asarray(img)
    if img.ndim not in (2, 3) or 0 in img.shape:
        raise ValueError(f"not an image: shape {img.shape}")
    if img.dtype == np.uint16:
        img = (img / 257).round().astype(np.uint8)
    elif img.dtype == bool:
        img = img.astype(np.uint8) * 255
    elif np.issubdtype(img.dtype, np.floating):
        img = (np.clip(img, 0, 1) * 255 if img.max() <= 1 else np.clip(img, 0, 255)).astype(np.uint8)
    elif img.dtype != np.uint8:
        raise ValueError(f"unsupported pixel type {img.dtype}")
    if img.ndim == 3:
        c = img.shape[2]
        if c in (2, 4):   # last channel is alpha: iPad exports are ink on transparent
            a = img[:, :, -1:].astype(np.float32) / 255
            img = (img[:, :, :-1] * a + 255 * (1 - a)).round().astype(np.uint8)
            c -= 1
        if c == 1:
            img = img[:, :, 0]
        elif c != 3:
            raise ValueError(f"unsupported number of channels: {c}")
    return img


class _OnnxBackend:
    def __init__(self, path: str):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

    def __call__(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logit, cam = self.sess.run(None, {"windows": batch})
        return 1 / (1 + np.exp(-logit)), cam


class _TorchBackend:
    def __init__(self, path: str, device: str | None):
        import torch

        from .model import build_detector
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_detector(pretrained=False).to(self.device).eval()
        self.model.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))
        self._acts, self._grads = None, None
        layer = self.model.layer4
        layer.register_forward_hook(lambda m, i, o: setattr(self, "_acts", o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "_grads", go[0]))

    def __call__(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        torch = self.torch
        x = torch.from_numpy(batch).to(self.device).requires_grad_(True)
        self.model.zero_grad()
        logits = self.model(x).squeeze(1)
        logits.sum().backward()
        weights = self._grads.mean(dim=(2, 3), keepdim=True)          # (N, C, 1, 1)
        cams = torch.relu((weights * self._acts).sum(dim=1)).detach()  # (N, h, w)
        return torch.sigmoid(logits).detach().cpu().numpy(), cams.cpu().numpy()


class Detector:
    def __init__(self, ckpt: str | None = None, metrics: str | None = None, device: str | None = None,
                 threshold: float | None = None):
        custom = ckpt is not None
        if ckpt is None:
            usable = [(c, m) for c, m in DEFAULT_CKPTS
                      if Path(c).exists() and (c.endswith(".onnx") or _torch_available())]
            if not usable:
                raise FileNotFoundError("No trained detector found (checkpoints/ or hwsd/weights/)")
            ckpt, metrics = usable[0]
        self.backend = _OnnxBackend(ckpt) if ckpt.endswith(".onnx") else _TorchBackend(ckpt, device)
        # The operating threshold chosen on validation for <=1% false positives.
        # No silent fallback: a guessed threshold (0.5) would accuse far more real writers.
        if threshold is None:
            if not metrics or not Path(metrics).exists():
                raise FileNotFoundError(f"threshold file {metrics!r} not found"
                                        + ("; pass metrics= or threshold= with a custom checkpoint" if custom else ""))
            threshold = json.loads(Path(metrics).read_text())["threshold_1pct_fpr_from_val"]
        self.threshold = float(threshold)
        self.ckpt = ckpt
        self._page_model = None if custom else "not loaded"     # a custom checkpoint never mixes with the bundled one

    def page_model(self):
        """(detector, settings) for whole pages; loaded on first use."""
        if self._page_model == "not loaded":
            meta = json.loads((_PKG_WEIGHTS / "detector_pages.json").read_text())
            self._page_model = (Detector(str(_PKG_WEIGHTS / "detector_pages.onnx"), threshold=meta["page_threshold"]), meta)
        return self._page_model

    def _windows(self, line: np.ndarray) -> tuple[np.ndarray, list[int]]:
        w = line.shape[1]
        if w < CROP_W:
            line = np.pad(line, ((0, 0), (0, CROP_W - w)), constant_values=255)
            w = CROP_W
        xs = list(range(0, w - CROP_W + 1, CROP_W // 2))
        if xs[-1] != w - CROP_W:
            xs.append(w - CROP_W)  # make sure the right edge is covered
        return line, xs

    def score_line(self, line: np.ndarray) -> LineResult:
        line = normalize_text_height(line)
        padded, xs = self._windows(line)
        batch = np.stack([padded[:, x:x + CROP_W] for x in xs]).astype(np.float32)[:, None] / 255.0
        probs, cams = self.backend(batch)

        heat = np.zeros(padded.shape, np.float32)
        count = np.zeros(padded.shape, np.float32)
        for cam, x in zip(cams, xs):
            cam = cv2.resize(cam.astype(np.float32), (CROP_W, padded.shape[0]),
                             interpolation=cv2.INTER_LINEAR)
            heat[:, x:x + CROP_W] += cam
            count[:, x:x + CROP_W] += 1
        heat = heat / np.maximum(count, 1)
        heat = heat[:, : line.shape[1]]
        if heat.max() > 0:
            heat /= heat.max()
        return LineResult(line, float(np.mean(probs)), heat)

    def analyze(self, img: np.ndarray, mode: str = "auto", kind: str = "auto") -> Verdict:
        """img: grayscale or BGR uint8. Accepts a whole photo or a single line crop.

        mode="auto" (default): pages go to the page model; with a custom checkpoint, same as "binary".
        mode="binary": lines are cut from the binarised page and scored by this model (up to 0.4.0).
        mode="grey": lines are found the same way but scored on their grey pixels
        (see preprocess_photo_grey); needs a threshold calibrated on grey photo lines.

        kind="auto" (default) treats a short, wide image as one line; "line" / "page" force the
        path. The two paths behave very differently, so Verdict.path records which one ran."""
        if mode not in ("auto", "binary", "grey") or kind not in ("auto", "line", "page"):
            raise ValueError(f"unknown mode {mode!r} or kind {kind!r}")
        img = as_uint8(img)
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # A short, wide image is already a line crop (e.g. a generated sample):
        # running the photo cleanup on it would only damage it.
        is_line = kind == "line" or (kind == "auto" and gray.shape[1] / gray.shape[0] > 4 and gray.shape[0] <= 200)
        path = "line" if is_line else "page-grey" if mode == "grey" else "page" if mode == "auto" and self._page_model else "page-binary"
        if int(gray.max()) - int(gray.min()) < 25:   # blank paper
            return Verdict(None, self.threshold, [], path)
        if path == "page":
            model, meta = self.page_model(); lines = page_lines(gray, rescue=meta.get("rescue", False), level=meta.get("level", False), pale=meta.get("pale", False),
                                                                    real_holes=meta.get("real_holes", False), paper=meta.get("paper", False))
            res = [model.score_line(ln) for ln in lines]
            if len(res) < meta["min_lines"]:
                return Verdict(None, model.threshold, res, "page-short" if res else path)
            score = float(np.mean([r.score for r in res]))
            if score >= model.threshold:      # blur looks like AI to the model: a flag needs sharp strokes. Nothing else changes.
                sharp = page_sharpness([r.image for r in res])
                if sharp is not None and sharp < meta.get("min_sharpness", 0):
                    return Verdict(None, model.threshold, res, "page-blurred")
            return Verdict(score, model.threshold, res, path)
        if is_line and not on_white_paper(gray):
            return Verdict(None, self.threshold, [], "line-photo")
        if is_line:
            lines = [gray]
        elif mode == "grey":
            from ..preprocess.pipeline import preprocess_photo_grey
            lines = preprocess_photo_grey(img)
        else:
            lines = preprocess_photo(img)
        if not lines:
            return Verdict(None, self.threshold, [], path)
        results = [self.score_line(ln) for ln in lines]
        return Verdict(float(np.mean([r.score for r in results])), self.threshold, results, path)


def overlay(result: LineResult) -> np.ndarray:
    """RGB image: the handwriting with the Grad-CAM heatmap laid over it."""
    base = cv2.cvtColor(result.image, cv2.COLOR_GRAY2BGR)
    color = cv2.applyColorMap((result.heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
    mixed = cv2.addWeighted(base, 0.6, color, 0.4, 0)
    return cv2.cvtColor(mixed, cv2.COLOR_BGR2RGB)
