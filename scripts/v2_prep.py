"""V2 data prep (CPU, run once before the overnight job).

1. Friends: render PDFs / copy photos into data/friends/<name>/pages/*.png (eval only).
2. New REAL training lines from GNHK's *train* split (GNHK test split stays held out):
   each handwritten line (words of type 'H', grouped by line_idx) is cut from the
   GREYSCALE photo with GNHK's own polygons, illumination flattened, resized to 64 px
   and paper-whitened -- the same treatment M3 gave IAM reals and One-DM fakes.
   NOT binarised: training fakes are grey anti-aliased ink, so binarised reals would
   hand the detector a free "pure black/white = real" shortcut.
   Only lines with 3-6 words are kept, matching the 3-6 word fakes, so line width
   can't separate the classes. Pages are split 90/10 into v2 train/val.

Writes data/v2_new/{train,val}/real/*.png + reals.jsonl (id, page, n_words, text).
"""
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from hwsd.generator.base import whiten_background
from hwsd.preprocess.pipeline import flatten_illumination

OUT = Path("data/v2_new")
MAX = {"train": 2000, "val": 200}


def friends() -> None:
    import fitz
    for d in sorted(Path("data/friends").iterdir()):
        if not (d / "raw").is_dir():
            continue
        pages = d / "pages"
        pages.mkdir(exist_ok=True)
        for f in sorted((d / "raw").iterdir()):
            if f.suffix.lower() == ".pdf":
                for i, pg in enumerate(fitz.open(f)):
                    out = pages / f"{f.stem}_p{i + 1}.png"
                    if not out.exists():
                        pg.get_pixmap(dpi=200).save(out)
            elif f.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                out = pages / f"{f.stem}.png"
                if not out.exists():
                    cv2.imwrite(str(out), cv2.imread(str(f)))
        print(d.name, len(list(pages.glob("*.png"))), "pages")


def to64(img: np.ndarray) -> np.ndarray:
    h, w = img.shape
    return cv2.resize(img, (max(1, round(w * 64 / h)), 64), interpolation=cv2.INTER_AREA)


def real_lines(page_bgr: np.ndarray, words: list[dict]):
    gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
    flat = (flatten_illumination(gray) * 255).astype(np.uint8)
    by_line: dict[int, list] = {}
    for w in words:
        if w.get("type") != "H" or w["text"].startswith("%"):
            continue
        p = w["polygon"]
        poly = np.array([[p["x0"], p["y0"]], [p["x1"], p["y1"]], [p["x2"], p["y2"]], [p["x3"], p["y3"]]], np.int32)
        by_line.setdefault(int(w["line_idx"]), []).append((poly, w["text"]))
    for idx, items in sorted(by_line.items()):
        if not 3 <= len(items) <= 6:
            continue
        polys = [p for p, _ in items]
        mask = np.zeros(gray.shape, np.uint8)
        cv2.fillPoly(mask, polys, 255)
        mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
        x, y, w, h = cv2.boundingRect(np.vstack(polys))
        if h < 20 or w < 60:
            continue
        crop = np.where(mask > 0, flat, 255)[y:y + h, x:x + w].astype(np.uint8)
        line = whiten_background(to64(crop))
        if (line < 128).mean() < 0.01:
            continue
        xs = [p[:, 0].min() for p in polys]
        text = " ".join(t for _, t in sorted(zip(xs, [t for _, t in items])))
        yield idx, len(items), text, line


def gnhk() -> None:
    files = sorted(Path("data/gnhk").glob("train-*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    rng = random.Random("v2-pages")
    pages = list(df.index)
    rng.shuffle(pages)
    val_pages = set(pages[: max(1, len(pages) // 10)])
    rows = {"train": [], "val": []}
    for i, row in df.iterrows():
        split = "val" if i in val_pages else "train"
        img = cv2.imdecode(np.frombuffer(row["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
        for idx, nw, text, line in real_lines(img, json.loads(row["annotations"])):
            rows[split].append((row["filename"], idx, nw, text, line))
    for split, items in rows.items():
        random.Random(f"v2-{split}").shuffle(items)
        items = items[: MAX[split]]
        d = OUT / split / "real"
        d.mkdir(parents=True, exist_ok=True)
        with open(OUT / split / "reals.jsonl", "w", encoding="utf-8") as log:
            for fn, idx, nw, text, line in items:
                sid = f"gnhk_{Path(fn).stem}_l{idx:02d}"
                cv2.imwrite(str(d / f"{sid}.png"), line)
                log.write(json.dumps({"id": sid, "page": fn, "n_words": nw, "text": text}) + "\n")
        print(split, len(items), "real lines (from", len({r[0] for r in items}), "pages)")


if __name__ == "__main__":
    friends()
    gnhk()
