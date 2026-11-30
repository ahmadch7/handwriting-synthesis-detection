"""Generator interface.

Backends (One-DM now, CONSTANT later) all implement `generate_word`. Line and
paragraph layout lives here, once, so swapping backends doesn't mean rewriting it.
That swap is also what the M5 generalization study needs: same text, same style
image, different generator.
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class GenerationResult:
    image: np.ndarray  # uint8 grayscale, ink=0, paper=255
    # Provenance travels with every output. The detector side uses it as ground
    # truth when building the fake/ dataset, so labels are never guessed.
    provenance: dict = field(default_factory=dict)

    def provenance_json(self) -> str:
        return json.dumps(self.provenance, indent=2)


def whiten_background(tile: np.ndarray) -> np.ndarray:
    """Make a generated word's paper pure white (255) without touching the ink.

    The VAE decodes each word with an uneven light-grey background (measured:
    median ~246, patches down to ~235). Pasted side by side, every word sits in a
    visible grey box -- an artifact a detector would learn in minutes ("boxes =
    fake") while learning nothing about the handwriting.

    v1 divided by the 90th percentile; that only fixed the brightest paper and
    left the darker patches, so the boxes stayed. v2: Otsu splits ink from paper,
    and everything at or above the darkest 10% of paper maps to 255. Ink is
    stretched by the same factor, so its relative tones are kept.
    """
    t, _ = cv2.threshold(tile, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    paper = tile[tile > t]
    if paper.size == 0:
        return tile
    white_point = max(float(np.percentile(paper, 10)), 1.0)
    return np.clip(tile.astype(np.float32) * (255.0 / white_point), 0, 255).astype(np.uint8)


class GeneratorBackend(ABC):
    name: str = "base"

    @abstractmethod
    def generate_word(self, style_line: np.ndarray, word: str, seed: int) -> np.ndarray:
        """Render one word in the style of `style_line` (a preprocessed 64 px line)."""

    def generate_line(self, style_line: np.ndarray, text: str, seed: int = 0,
                      word_gap: int = 16) -> GenerationResult:
        words = [w for w in text.split() if w]
        if not words:
            raise ValueError("text is empty")
        imgs = [whiten_background(self.generate_word(style_line, w, seed + i))
                for i, w in enumerate(words)]
        h = max(im.shape[0] for im in imgs)
        # Bottom-align words so the baseline lines up. Crude: descenders (g, y, p)
        # sit lower in real writing. Proper baseline estimation is an M2 task.
        padded = [np.vstack([np.full((h - im.shape[0], im.shape[1]), 255, np.uint8), im])
                  for im in imgs]
        gap = np.full((h, word_gap), 255, np.uint8)
        parts = []
        for i, im in enumerate(padded):
            parts.append(im)
            if i < len(padded) - 1:
                parts.append(gap)
        line = np.hstack(parts)
        prov = {"generator": self.name, "seed": seed, "text": text,
                "created_unix": int(time.time()), "synthetic": True}
        return GenerationResult(line, prov)
