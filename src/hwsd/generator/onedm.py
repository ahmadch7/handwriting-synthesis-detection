"""One-DM backend (Dai et al., ECCV 2024). Milestone 2.

Setup:
    git clone https://github.com/dailenson/One-DM third_party/One-DM
    # download pretrained weights per that repo's README into third_party/One-DM/model_zoo/
    # read the repo's LICENSE before redistributing weights or outputs commercially

Integration steps (do them in order, test after each):
    1. Run One-DM's own test script unmodified on the 2060. Confirm it fits in 6 GB
       (if not: batch size 1, fp16, or Colab).
    2. Find the function in their test script that takes (style image, content text)
       and returns an image tensor. Import it here instead of copy-pasting.
    3. Match their style-image preprocessing (height, normalisation) to ours.
       Mismatched input scaling is the #1 cause of garbage output.
    4. Convert their output tensor to uint8 grayscale ink=0/paper=255.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import GeneratorBackend


class OneDMBackend(GeneratorBackend):
    name = "one-dm"

    def __init__(self, repo_dir: str | Path = "third_party/One-DM", device: str = "cuda"):
        self.repo_dir = Path(repo_dir)
        self.device = device
        self._model = None

    def _load(self):
        if not self.repo_dir.exists():
            raise FileNotFoundError(
                f"One-DM not found at {self.repo_dir}. See setup notes in {__file__}."
            )
        # TODO(M2): sys.path.insert(0, str(self.repo_dir)); build model; load weights.
        raise NotImplementedError("One-DM integration is Milestone 2 (docs/PLAN.md)")

    def generate_word(self, style_line: np.ndarray, word: str, seed: int) -> np.ndarray:
        if self._model is None:
            self._load()
        raise NotImplementedError
