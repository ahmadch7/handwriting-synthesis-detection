"""M5 experiment 2: does training on TWO kinds of fake teach the detector to generalize?

python scripts/build_mix.py

Fonts are split into two disjoint groups:
    group A (7 fonts)  -> used in training/validation fakes, alongside One-DM fakes
    group B (6 fonts)  -> only in the final test, never seen in training
Writes:
    data/m5_mix/{train,val}/{real,fake}   real = M3 real; fake = half One-DM + half font-A
    data/m5_mix/test/{real,fake}          = M3 One-DM test (to confirm One-DM is still caught)
    data/m5_fontB/test/{real,fake}        = M3 test real + font-B fakes (the real question)
"""

import csv
import random
import shutil
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))
from build_font_fakes import render_line

FONTS = sorted(Path("third_party/fonts").glob("*.ttf"))
GROUP_A, GROUP_B = FONTS[:7], FONTS[7:]
IAM_SPLIT = {"train": "train", "val": "validation", "test": "test"}


def texts(split: str) -> list[str]:
    with open(Path("data/iam") / IAM_SPLIT[split] / "labels.csv", encoding="utf-8") as f:
        return [r["text"] for r in csv.DictReader(f)]


def font_fakes(dst: Path, n: int, fonts: list[Path], split: str, seed: str) -> None:
    rng = random.Random(seed)
    pool = texts(split)
    for k in range(n):
        words = [w for w in rng.choice(pool).split() if w][: rng.randint(3, 6)] or ["the"]
        cv2.imwrite(str(dst / f"font_{split}_{k:05d}.png"), render_line(words, fonts[k % len(fonts)], rng))


def copy_all(src: Path, dst: Path, files=None) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for p in files if files is not None else sorted(src.glob("*.png")):
        shutil.copy(p, dst / p.name)


def main():
    print("group A:", [f.name for f in GROUP_A])
    print("group B:", [f.name for f in GROUP_B])
    m3 = Path("data/m3")
    for split in ("train", "val"):
        out = Path("data/m5_mix") / split
        copy_all(m3 / split / "real", out / "real")
        onedm = sorted((m3 / split / "fake").glob("*.png"))
        half = len(onedm) // 2
        copy_all(m3 / split / "fake", out / "fake", onedm[:half])
        font_fakes(out / "fake", len(onedm) - half, GROUP_A, split, f"mix-{split}")
        print(split, "real", len(list((out / "real").glob("*.png"))),
              "fake", len(list((out / "fake").glob("*.png"))))
    copy_all(m3 / "test" / "real", Path("data/m5_mix/test/real"))
    copy_all(m3 / "test" / "fake", Path("data/m5_mix/test/fake"))
    fb = Path("data/m5_fontB/test")
    copy_all(m3 / "test" / "real", fb / "real")
    (fb / "fake").mkdir(parents=True, exist_ok=True)
    font_fakes(fb / "fake", len(list((m3 / "test" / "real").glob("*.png"))), GROUP_B, "test", "fontB")
    print("fontB test fake", len(list((fb / "fake").glob("*.png"))))


if __name__ == "__main__":
    main()
