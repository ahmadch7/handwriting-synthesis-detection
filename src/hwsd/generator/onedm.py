"""One-DM backend (Dai et al., ECCV 2024, MIT licence).

Setup is done by SETUP_M2.bat, which puts:
    third_party/One-DM/                     code (git clone)
    third_party/One-DM/model_zoo/One-DM-ckpt.pt
    third_party/One-DM/data/unifont.pickle  printed glyphs = the "what to write" input
and caches the Stable Diffusion 1.5 VAE from Hugging Face.

How One-DM works, briefly:
  - It's a latent diffusion model. It starts from random noise in the VAE's latent
    space (4 x H/8 x W/8) and denoises it over 50 DDIM steps.
  - Each step is conditioned on three things:
      style   = one grayscale word/line image of the target writer (64 px tall)
      laplace = an edge map of that image. High-frequency detail (slant, stroke
                joins) is where individual style lives; feeding it separately is
                One-DM's main contribution.
      content = the text to write, as 16x16 printed Unifont glyphs, one per char.
  - The VAE decoder turns the final latent into a 64 px tall image, 32 px per char.
"""

from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from .base import GeneratorBackend

STYLE_MAX_W = 352  # One-DM's style_len: style images wider than this get truncated
VAE_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"  # runwayml/ repo was taken down


def laplace_map(style: np.ndarray) -> np.ndarray:
    """Edge map in One-DM's format: uint8, 255 on edges, 0 elsewhere.

    One-DM ships these precomputed and doesn't say how they were made. Reverse-
    engineered against their IAM64_laplace files: a 1-tap Laplacian with negative
    values clipped to 0 (cv2.CV_8U saturates), then an Otsu threshold.
    Overlap (IoU) with their files: 0.997 and 0.974 on the two samples checked.
    """
    lap = cv2.Laplacian(style, cv2.CV_8U, ksize=1)
    _, edges = cv2.threshold(lap, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return edges


IAM_INK_LEVEL = 77  # median grey of ink pixels in One-DM's IAM64 training images


def soften_ink(line: np.ndarray) -> np.ndarray:
    """Make our pure-black-on-white crops look like IAM's grey-ink scans.

    Our cleanup outputs ink = 0. One-DM was trained on scans where ink is grey
    (median 77/255) with soft edges. Feeding it out-of-range input made it produce
    heavier, more generic strokes. Linear remap 0 -> 77, 255 -> 255, then a light
    blur to give stroke edges the anti-aliasing a scanner would.
    """
    scale = (255 - IAM_INK_LEVEL) / 255
    out = 255 - (255 - line.astype(np.float32)) * scale
    out = cv2.GaussianBlur(out, (3, 3), 0.6)
    return out.clip(0, 255).astype(np.uint8)


def _is_binary_like(img: np.ndarray) -> bool:
    """True for our cleanup output: ink pixels are pure black.

    Measured: our crops have ink median 0, an IAM scan has ink median 97.
    (Counting near-black/near-white pixels didn't separate them: resizing our
    binary crops creates grey edge pixels, 94% extreme vs IAM's 79%.)
    """
    ink = img[img < 200]
    return ink.size > 0 and float(np.median(ink)) < 40


def prepare_style(line: np.ndarray, soften: bool = True) -> np.ndarray:
    """Our 64 px line crop -> One-DM style input (uint8, ink dark, paper 255).

    Cut at a word gap before STYLE_MAX_W so the model doesn't see half a letter.
    """
    if line.shape[0] != 64:
        w = max(1, round(line.shape[1] * 64 / line.shape[0]))
        line = cv2.resize(line, (w, 64), interpolation=cv2.INTER_AREA)
    # Only soften our binarized crops. Real grey scans (like IAM) already match.
    if soften and _is_binary_like(line):
        line = soften_ink(line)
    if line.shape[1] <= STYLE_MAX_W:
        return line
    ink_cols = (line < 128).any(axis=0)
    # Last blank column run (>= 6 px wide) before the limit = a gap between words.
    cut, run = STYLE_MAX_W, 0
    for x in range(STYLE_MAX_W - 1, STYLE_MAX_W // 2, -1):
        run = run + 1 if not ink_cols[x] else 0
        if run >= 6:
            cut = x + run
            break
    return line[:, :cut]


@contextlib.contextmanager
def _cwd(path: Path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


class OneDMBackend(GeneratorBackend):
    name = "one-dm"

    def __init__(self, repo_dir: str | Path = "third_party/One-DM", device: str | None = None,
                 steps: int = 50, ckpt: str = "model_zoo/One-DM-ckpt.pt",
                 soften_style: bool = True):
        self.repo_dir = Path(repo_dir).resolve()
        self.ckpt = self.repo_dir / ckpt
        self.steps = steps
        self.device = device
        self.soften_style = soften_style
        self._loaded = False

    def _load(self):
        import torch

        if not self.ckpt.exists():
            raise FileNotFoundError(f"{self.ckpt} missing. Run SETUP_M2.bat first.")
        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # One-DM isn't a package; its modules import each other by top-level name
        # (e.g. "from models.unet import ..."), so its folder must be on sys.path.
        if str(self.repo_dir) not in sys.path:
            sys.path.insert(0, str(self.repo_dir))
        from data_loader.loader import ContentData
        from diffusers import AutoencoderKL
        from models.diffusion import Diffusion
        from models.unet import UNetModel
        from parse_config import assert_and_infer_cfg, cfg, cfg_from_file

        cfg_from_file(str(self.repo_dir / "configs" / "IAM64.yml"))
        assert_and_infer_cfg()

        # Same architecture arguments as One-DM's test.py.
        self.unet = UNetModel(
            in_channels=cfg.MODEL.IN_CHANNELS, model_channels=cfg.MODEL.EMB_DIM,
            out_channels=cfg.MODEL.OUT_CHANNELS, num_res_blocks=cfg.MODEL.NUM_RES_BLOCKS,
            attention_resolutions=(1, 1), channel_mult=(1, 1), num_heads=cfg.MODEL.NUM_HEADS,
            context_dim=cfg.MODEL.EMB_DIM,
        ).to(self.device)
        self.unet.load_state_dict(torch.load(self.ckpt, map_location="cpu", weights_only=True))
        self.unet.eval()

        self.vae = AutoencoderKL.from_pretrained(VAE_ID, subfolder="vae").to(self.device)
        self.vae.requires_grad_(False)

        self.diffusion = Diffusion(device=self.device)
        with _cwd(self.repo_dir):  # ContentData opens "data/unifont.pickle" relative to cwd
            self.content = ContentData()
        self.supported = set(self.content.letter2index)
        self._loaded = True

    def generate_word(self, style_line: np.ndarray, word: str, seed: int) -> np.ndarray:
        import torch

        if not self._loaded:
            self._load()
        bad = sorted(set(word) - self.supported)
        if bad:
            raise ValueError(f"One-DM can't write these characters: {bad}")

        style = prepare_style(style_line, soften=self.soften_style)
        lap = laplace_map(style)
        to_t = lambda a: torch.from_numpy(a.astype(np.float32) / 255.0)[None, None].to(self.device)
        style_t, lap_t = to_t(style), to_t(lap)

        text_ref = self.content.get_content(word).to(self.device)  # (1, len, 16, 16)
        g = torch.Generator(device=self.device).manual_seed(seed)
        # Latent: 4 channels, 64/8 = 8 tall, 32 px per character / 8 = 4 per char wide.
        x = torch.randn((1, 4, style_t.shape[2] // 8, (text_ref.shape[1] * 32) // 8),
                        generator=g, device=self.device)
        torch.manual_seed(seed)  # DDIM with eta=0 adds no noise, but be deterministic anyway
        out = self.diffusion.ddim_sample(self.unet, self.vae, 1, x, style_t, lap_t, text_ref,
                                         self.steps, 0.0)
        img = (out[0].mean(dim=0).numpy() * 255).clip(0, 255).astype(np.uint8)
        return img
