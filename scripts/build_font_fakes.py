"""M5: a second, completely different "generator" -- handwriting fonts.

python scripts/build_font_fakes.py --fonts third_party/fonts --out data/m5_font

Writes data/m5_font/test/{real,fake}/. Real = the same 700 held-out IAM lines as the
M3 test split (copied), fake = the same kind of text rendered with handwriting fonts.
The detector was trained only on One-DM fakes. If it still catches font fakes, it
learned something general about "not written by a hand"; if it doesn't, it learned
One-DM's specific fingerprint. Either answer is the M5 result.

To make fonts look like scanned handwriting rather than clean digital text, each
word gets: random size, grey ink (like IAM scans), slight blur, small rotation and
baseline jitter, random word gaps. Then the same height-normalisation and paper
whitening as everything else.
"""

import argparse
import csv
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hwsd.generator.base import whiten_background

IAM_TEST = Path("data/iam/test")
M3_TEST_REAL = Path("data/m3/test/real")


def render_word(word: str, font: ImageFont.FreeTypeFont, ink: int, rng: random.Random) -> np.ndarray:
    l, t, r, b = font.getbbox(word)
    w, h = r - l + 20, b - t + 20
    img = Image.new("L", (w, h), 255)
    ImageDraw.Draw(img).text((10 - l, 10 - t), word, font=font, fill=ink)
    img = img.rotate(rng.uniform(-3, 3), resample=Image.BICUBIC, expand=True, fillcolor=255)
    arr = np.asarray(img)
    rows = np.where((arr < 200).any(axis=1))[0]
    cols = np.where((arr < 200).any(axis=0))[0]
    if rows.size == 0:
        return arr
    return arr[max(rows[0] - 2, 0): rows[-1] + 3, max(cols[0] - 2, 0): cols[-1] + 3]


def render_line(words: list[str], font_path: Path, rng: random.Random) -> np.ndarray:
    size = rng.randint(44, 64)
    font = ImageFont.truetype(str(font_path), size)
    ink = rng.randint(40, 120)  # IAM ink median is ~90; vary around it
    tiles = [render_word(w, font, ink, rng) for w in words]
    h = max(t.shape[0] for t in tiles) + 12
    gaps = [rng.randint(int(size * 0.25), int(size * 0.7)) for _ in tiles[:-1]]
    canvas = np.full((h, sum(t.shape[1] for t in tiles) + sum(gaps) + 10), 255, np.uint8)
    x = 5
    for i, t in enumerate(tiles):
        y = max(0, min(h - t.shape[0], (h - t.shape[0]) // 2 + rng.randint(-4, 4)))
        region = canvas[y:y + t.shape[0], x:x + t.shape[1]]
        canvas[y:y + t.shape[0], x:x + t.shape[1]] = np.minimum(region, t)
        x += t.shape[1] + (gaps[i] if i < len(gaps) else 0)
    canvas = cv2.GaussianBlur(canvas, (3, 3), rng.uniform(0.4, 1.0))
    w64 = max(1, round(canvas.shape[1] * 64 / canvas.shape[0]))
    return whiten_background(cv2.resize(canvas, (w64, 64), interpolation=cv2.INTER_AREA))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts", default="third_party/fonts")
    ap.add_argument("--out", default="data/m5_font")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    fonts = sorted(Path(a.fonts).glob("*.ttf"))
    if not fonts:
        raise SystemExit(f"no .ttf fonts in {a.fonts}")
    out = Path(a.out) / "test"
    (out / "real").mkdir(parents=True, exist_ok=True)
    (out / "fake").mkdir(parents=True, exist_ok=True)

    with open(IAM_TEST / "labels.csv", encoding="utf-8") as f:
        texts = [r["text"] for r in csv.DictReader(f)]
    reals = sorted(M3_TEST_REAL.glob("*.png"))
    rng = random.Random(a.seed)
    log = []
    for k, rp in enumerate(reals):
        shutil.copy(rp, out / "real" / rp.name)
        n_words = rng.randint(3, 6)
        words = [w for w in rng.choice(texts).split() if w][:n_words] or ["the"]
        font = fonts[k % len(fonts)]
        cv2.imwrite(str(out / "fake" / f"font_{k:05d}.png"), render_line(words, font, rng))
        log.append(f"font_{k:05d}.png,{font.name},{' '.join(words)}")
    (out / "fake_fonts.csv").write_text("file,font,text\n" + "\n".join(log), encoding="utf-8")
    print(f"{len(reals)} real + {len(reals)} font fakes from {len(fonts)} fonts -> {out}")


if __name__ == "__main__":
    main()
