"""Turn a folder of raw handwriting photos into 64 px line crops.

python scripts/preprocess_folder.py raw_photos/ data/real/ahmad
"""

import argparse
from pathlib import Path

import cv2

from hwsd.preprocess import preprocess_photo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("dst")
    a = p.parse_args()
    dst = Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for img_path in sorted(Path(a.src).iterdir()):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        for i, line in enumerate(preprocess_photo(img)):
            cv2.imwrite(str(dst / f"{img_path.stem}_line{i:02d}.png"), line)
            n += 1
    print(f"wrote {n} line images to {dst}")


if __name__ == "__main__":
    main()
