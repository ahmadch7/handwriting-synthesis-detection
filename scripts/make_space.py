"""Assemble a self-contained Hugging Face Space folder (detector only) in hf_space/.

python scripts/make_space.py

Copies only what inference needs: the preprocess + detector code, the final detector
weights and its threshold. No dataset images, no generator, no third-party weights.
"""

import shutil
from pathlib import Path

OUT = Path("hf_space")
FILES = {
    "space/app.py": "app.py",
    "src/hwsd/__init__.py": "hwsd/__init__.py",
    "src/hwsd/preprocess/__init__.py": "hwsd/preprocess/__init__.py",
    "src/hwsd/preprocess/pipeline.py": "hwsd/preprocess/pipeline.py",
    "src/hwsd/detector/model.py": "hwsd/detector/model.py",
    "src/hwsd/detector/dataset.py": "hwsd/detector/dataset.py",
    "src/hwsd/detector/infer.py": "hwsd/detector/infer.py",
    "checkpoints/detector_mix.pt": "checkpoints/detector_mix.pt",
    "outputs/m5/mix_metrics.json": "outputs/m5/mix_metrics.json",
}
README = """---
title: AI Handwriting Detector
emoji: ✍️
colorFrom: gray
colorTo: blue
sdk: gradio
sdk_version: {gradio_version}
app_file: app.py
pinned: false
license: other
---

Detects AI-generated handwriting and shows which strokes drove the decision (Grad-CAM).
ResNet-18 trained on IAM handwriting (non-commercial research use) vs. One-DM diffusion
fakes and handwriting fonts. Results, method and limitations are in the project repo.

Non-commercial research and educational use only, following the IAM database terms.
The output is a statistical signal, not proof of misconduct.
"""
REQS = """--extra-index-url https://download.pytorch.org/whl/cpu
torch
torchvision
opencv-python-headless
numpy
pillow
"""


def main():
    import gradio

    if OUT.exists():
        shutil.rmtree(OUT)
    for src, dst in FILES.items():
        d = OUT / dst
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, d)
    # Detector package init without the training module (it isn't shipped).
    (OUT / "hwsd/detector/__init__.py").write_text(
        "from .infer import Detector, overlay\n\n__all__ = [\"Detector\", \"overlay\"]\n")
    (OUT / "README.md").write_text(README.format(gradio_version=gradio.__version__), encoding="utf-8")
    (OUT / "requirements.txt").write_text(REQS)
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6
    print(f"wrote {OUT} ({size:.0f} MB)")


if __name__ == "__main__":
    main()
