"""Generate handwriting in a given style with One-DM, comparing style inputs.

python scripts/generate.py                       # default comparison set below
python scripts/generate.py --style path.png      # one custom style
python scripts/generate.py --text "Hi there" --seeds 1

Writes outputs/<run>/<name>_seed<N>.png + .json provenance and a labelled SHEET.png.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from hwsd.generator import OneDMBackend

PANGRAM = "data/real/ahmad/Untitled Notebook 2_page-0001_line00.png"
NOTES = "data/real/ahmad/WhatsApp Image 2026-11-28 at 8.29.08 PM (4)_line01.png"
IAM_CONTROL = "third_party/One-DM/data/IAM64-new/test/168/c04-110-03-08.png"

# (label, style image, soften ink?)  -- the experiment from 2026-11-29:
# 2026-11-29 run 1: softening the pangram made it worse (lost style, drifted to IAM look);#   notes line softened was best. Run 2: notes raw vs notes soft.
DEFAULT_SET = [
    ("1_pangram_raw", PANGRAM, False),
    ("2_notes_raw", NOTES, False),
    ("3_notes_soft", NOTES, True),
    ("4_iam_control", IAM_CONTROL, True),  # grey scan: softening is skipped automatically
]


def label(img: np.ndarray, text: str, width: int = 230) -> np.ndarray:
    pad = np.full((img.shape[0], width), 255, np.uint8)
    cv2.putText(pad, text, (4, img.shape[0] // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 0, 1)
    return np.hstack([pad, img])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--text", default="Hello my name is Ahmad and this is a test of my handwriting.")
    p.add_argument("--style", help="custom style image; default runs the comparison set")
    p.add_argument("--raw", action="store_true", help="don't soften the custom style's ink")
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--out", default="outputs/" + time.strftime("%Y%m%d_%H%M"))
    a = p.parse_args()

    styles = [("custom", a.style, not a.raw)] if a.style else DEFAULT_SET
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gen = OneDMBackend()
    rows = []

    for name, path, soften in styles:
        style = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if style is None:
            print(f"SKIP {name}: can't read {path}")
            continue
        gen.soften_style = soften
        rows.append(label(style, f"{name} STYLE IN"))
        for seed in range(a.seeds):
            t = time.time()
            res = gen.generate_line(style, a.text, seed=seed)
            dt = time.time() - t
            stem = f"{name}_seed{seed}"
            cv2.imwrite(str(out / f"{stem}.png"), res.image)
            res.provenance.update({"style_image": path, "soften": soften, "seconds": round(dt, 1)})
            (out / f"{stem}.json").write_text(json.dumps(res.provenance, indent=2))
            rows.append(label(res.image, stem))
            print(f"{stem}: {res.image.shape[1]}x{res.image.shape[0]} px in {dt:.1f}s")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}, "
              f"peak memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    w = max(r.shape[1] for r in rows)
    sheet = np.vstack([np.pad(r, ((6, 6), (0, w - r.shape[1])), constant_values=255) for r in rows])
    cv2.imwrite(str(out / "SHEET.png"), sheet)
    print(f"wrote {out / 'SHEET.png'}")


if __name__ == "__main__":
    main()
