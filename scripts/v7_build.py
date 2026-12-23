"""V7 data: V6 + real pen writing photographed by many people.

python scripts/v7_build.py

Why: V6 failed because 22-25% of real lines in other people's phone photos scored above 0.5. Its
"real" class held scans and print-outs, but no photographed pen ink from strangers.

GNHK train-split pages (515) are shuffled once with a fixed seed and cut in half:
  half A (257 pages): up to 8 lines per page become extra REAL examples. Lines are found and cut by
                      preprocess_photo_grey, exactly as an uploaded photo is. Pages with more than
                      10% printed words are skipped (typed text labelled "human" would be wrong).
  half B (258 pages): never trained on. The only pages used to pick V7's thresholds
                      (names saved to outputs/m11/calib_pages.txt).
GNHK gives no writer IDs, so one writer could appear in both halves; the GNHK test split, CVL,
IMGUR5K, friends and Ahmad's photos stay untouched.
The same number of extra FAKES is added (One-DM in GNHK writers' styles, and VATr++), so "photo"
or "class size" is no hint. Training also uses --photo-grey-aug 0.5 for both classes, so that
"looks photographed" cannot mean "human".
"""
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from hwsd.preprocess.pipeline import preprocess_photo_grey
from v6_build import copy

OUT, LOG = Path("data/v7"), Path("outputs/m11")
PER_PAGE, MIN_W, VAL_SHARE = 8, 128, 0.1


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    LOG.mkdir(parents=True, exist_ok=True)
    rng = random.Random("v7")
    df = pd.concat([pd.read_parquet(f) for f in sorted(Path("data/gnhk").glob("train-*.parquet"))])
    names = sorted(df["filename"]); assert len(names) == len(set(names)) == 515
    rng.shuffle(names)
    train_pages, calib = names[:257], names[257:]
    (LOG / "calib_pages.txt").write_text("\n".join(sorted(calib)))
    val_pages = set(train_pages[:round(VAL_SHARE * len(train_pages))])
    rows, skipped = df.set_index("filename"), 0
    n_real = {"train": 0, "val": 0}
    for name in sorted(train_pages):
        r = rows.loc[name]
        words = [w for w in json.loads(r["annotations"]) if not w["text"].startswith("%")]
        if not words or np.mean([w.get("type") != "H" for w in words]) > 0.10:
            skipped += 1; continue
        img = cv2.imdecode(np.frombuffer(r["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
        lines = [(i, ln) for i, ln in enumerate(preprocess_photo_grey(img)) if ln.shape[1] >= MIN_W]
        split = "val" if name in val_pages else "train"
        d = OUT / split / "real"; d.mkdir(parents=True, exist_ok=True)
        for i, ln in rng.sample(lines, min(PER_PAGE, len(lines))):
            cv2.imwrite(str(d / f"gnhk_{Path(name).stem}_{i:02d}.png"), ln); n_real[split] += 1
    print("GNHK pages: train half", len(train_pages), "skipped (printed text)", skipped, "calibration half", len(calib), "lines", n_real)

    vatr_used = {Path(k["src"]).name for k in json.loads(Path("outputs/v6_kit/key.json").read_text())["lines"] if k["kind"] == "vatr"}
    for split in ("train", "val"):
        need = n_real[split]
        vatr = [p for p in sorted(Path(f"data/m6_vatr/{split}/fake").glob("*.png")) if p.name not in vatr_used]
        one = sorted(Path(f"data/v2_new/{split}/fake").glob("*.png"))
        k = min(len(vatr), need // 3)
        pick = [("vatr", p) for p in rng.sample(vatr, k)] + [("gn1dm", p) for p in rng.sample(one, min(len(one), need - k))]
        d = OUT / split / "fake"; d.mkdir(parents=True, exist_ok=True)
        for tag, p in pick:
            shutil.copy2(p, d / f"{tag}_{p.name}")
        print(split, "extra fakes", len(pick), "for", need, "extra reals")
        for label in ("real", "fake"):
            copy(f"data/v6/{split}/{label}", OUT / split / label, prefix="v6_")
    for label in ("real", "fake"):
        copy(f"data/v6/test/{label}", OUT / "test" / label)
    for split in ("train", "val", "test"):
        print(split, {lab: len(list((OUT / split / lab).glob("*.png"))) for lab in ("real", "fake")})


if __name__ == "__main__":
    main()
