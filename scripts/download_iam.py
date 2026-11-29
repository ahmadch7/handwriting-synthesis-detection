"""Download IAM line images (Teklia/IAM-line on Hugging Face, MIT licence) to data/iam/.

python scripts/download_iam.py

Writes data/iam/<split>/<index>.png plus data/iam/<split>/labels.csv (filename,text).
The HF splits follow the standard IAM line split, which is writer-independent: no
writer appears in more than one split. That's the property the detector's test set
needs, so keep using these splits when you add fakes in M3.

Images come at 128 px tall; preprocessing/dataset code resizes to 64.
"""

import argparse
import csv
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/iam")
    p.add_argument("--limit", type=int, default=0, help="max images per split (0 = all)")
    a = p.parse_args()

    ds = load_dataset("Teklia/IAM-line")
    for split, rows in ds.items():
        out = Path(a.out) / split
        out.mkdir(parents=True, exist_ok=True)
        n = len(rows) if a.limit <= 0 else min(a.limit, len(rows))
        with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["filename", "text"])
            for i in tqdm(range(n), desc=split):
                row = rows[i]
                name = f"{i:05d}.png"
                # Grayscale PNG: lossless, so no JPEG artifacts get baked in that the
                # detector could later mistake for a "real vs fake" signal.
                row["image"].convert("L").save(out / name)
                w.writerow([name, row["text"]])
        print(f"{split}: {n} images -> {out}")


if __name__ == "__main__":
    main()
