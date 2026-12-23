"""Run the trained detector on a handwriting image and explain the decision.

Pipeline for one image (a photo or a line crop):
    photo -> preprocess_photo() line crops (or use the image as one line if it
    already looks like a clean line) -> same text-height normalisation as training
    -> 256-px windows with 50% overlap -> P(synthetic) per window -> mean per line
    -> mean over lines.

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

from ..preprocess import preprocess_photo
from .lines import CROP_W, normalize_text_height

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
    score: float
    threshold: float
    lines: list[LineResult]

    @property
    def label(self) -> str:
        if self.score >= self.threshold:
            return "Likely AI-generated"
        if self.score >= self.threshold / 2:
            return "Inconclusive"
        return "Likely human-written"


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
    def __init__(self, ckpt: str | None = None, metrics: str | None = None, device: str | None = None):
        if ckpt is None:
            usable = [(c, m) for c, m in DEFAULT_CKPTS
                      if Path(c).exists() and (c.endswith(".onnx") or _torch_available())]
            if not usable:
                raise FileNotFoundError("No trained detector found (checkpoints/ or hwsd/weights/)")
            ckpt, metrics = usable[0]
        self.backend = _OnnxBackend(ckpt) if ckpt.endswith(".onnx") else _TorchBackend(ckpt, device)
        # The operating threshold chosen on validation for <=1% false positives.
        self.threshold = (json.loads(Path(metrics).read_text())["threshold_1pct_fpr_from_val"]
                          if metrics and Path(metrics).exists() else 0.5)
        self.ckpt = ckpt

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

    def analyze(self, img: np.ndarray, mode: str = "binary") -> Verdict:
        """img: grayscale or BGR uint8. Accepts a whole photo or a single line crop.

        mode="binary" (default): lines are cut from the binarised page (original behaviour).
        mode="grey": lines are found the same way but scored on their grey pixels
        (see preprocess_photo_grey); needs a threshold calibrated on grey photo lines."""
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # A short, wide image is already a line crop (e.g. a generated sample):
        # running the photo cleanup on it would only damage it.
        if gray.shape[1] / gray.shape[0] > 4 and gray.shape[0] <= 200:
            lines = [gray]
        elif mode == "grey":
            from ..preprocess.pipeline import preprocess_photo_grey
            lines = preprocess_photo_grey(img) or [gray]
        else:
            lines = preprocess_photo(img) or [gray]
        results = [self.score_line(ln) for ln in lines]
        return Verdict(float(np.mean([r.score for r in results])), self.threshold, results)


def overlay(result: LineResult) -> np.ndarray:
    """RGB image: the handwriting with the Grad-CAM heatmap laid over it."""
    base = cv2.cvtColor(result.image, cv2.COLOR_GRAY2BGR)
    color = cv2.applyColorMap((result.heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
    mixed = cv2.addWeighted(base, 0.6, color, 0.4, 0)
    return cv2.cvtColor(mixed, cv2.COLOR_BGR2RGB)
