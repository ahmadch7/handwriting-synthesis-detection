"""Cut every printed line out of phone photos of the V6 kit (scripts/v6_make_kit.py).

python scripts/v6_ingest.py data/v6_photos

Photo folder layout: one sub-folder per phone, any file names, e.g.
    data/v6_photos/iphone13/IMG_0412.jpg
    data/v6_photos/pixel7/PXL_2026....jpg
The sub-folder name is kept as the phone id (used to hold out a phone later).

For each photo: find the ArUco markers -> page number and a homography to the printed page ->
warp the photo onto the 300 dpi page -> flatten lighting (same as the grey scoring path) ->
crop each line by its printed rectangle -> paper-whiten -> 64 px height.
Writes data/v6_photo/{train,val,test}/{real,fake}/*.png, data/v6_photo/manifest.csv and
data/v6_photo/pages/<photo>.png (the warped page with markers and footer blanked, for scoring
the whole page the way the app does). Pages 15-16 -> val, 17-20 -> test.
"""
import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from hwsd.generator.base import whiten_background
from hwsd.preprocess.pipeline import flatten_illumination, normalize_height, to_gray

KEY = json.loads(Path("outputs/v6_kit/key.json").read_text())
W, H = KEY["page_size"]
MARK = KEY["marker"]
BOXES = KEY["marker_boxes"]
VAL_PAGES = {15, 16}
PAD = 10
EXTS = {".jpg", ".jpeg", ".png", ".heic", ".webp"}


def corners_on_page(c):
    x, y = BOXES[c]
    return np.float32([[x, y], [x + MARK, y], [x + MARK, y + MARK], [x, y + MARK]])


def ink_crop(crop):
    """Same order as preprocess_photo_grey: tight box around the ink (+4 px), 64 px height, whiten."""
    _, ink = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))   # drop speckle
    ys, xs = np.where(ink > 0)
    if len(xs) < 30:
        return None
    y0, y1 = max(ys.min() - 4, 0), min(ys.max() + 5, crop.shape[0])
    x0, x1 = max(xs.min() - 4, 0), min(xs.max() + 5, crop.shape[1])
    return whiten_background(normalize_height(crop[y0:y1, x0:x1]))


def find_page(img, detector):
    gray = to_gray(img)
    found, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        # Big photos: markers can be too large/small for default params; retry at half size.
        small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        found, ids, _ = detector.detectMarkers(small)
        if ids is None:
            return None, None, 0
        found = [f * 2 for f in found]
    pages = Counter(int(i) // 4 + 1 for i in ids.ravel())
    page = pages.most_common(1)[0][0]
    src, dst = [], []
    for f, i in zip(found, ids.ravel()):
        if int(i) // 4 + 1 == page:
            src.append(f.reshape(4, 2)); dst.append(corners_on_page(int(i) % 4))
    n = len(src)
    if n < 2:
        return page, None, n
    Hm, _ = cv2.findHomography(np.concatenate(src), np.concatenate(dst), cv2.RANSAC, 4.0)
    return page, Hm, n


def main(photo_root, out=None):
    OUT = Path(out) if out else Path("data/v6_photo")
    for sub in ("train", "val", "test", "pages"):          # never mix two ingests in one folder
        shutil.rmtree(OUT / sub, ignore_errors=True)
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250),
                                       cv2.aruco.DetectorParameters())
    lines_by_page = {}
    for k in KEY["lines"]:
        lines_by_page.setdefault(k["page"], []).append(k)
    (OUT / "pages").mkdir(parents=True, exist_ok=True)
    rows, problems, seen = [], [], Counter()
    photos = sorted(p for p in Path(photo_root).rglob("*") if p.suffix.lower() in EXTS)
    for ph in photos:
        img = cv2.imread(str(ph))
        if img is None:
            problems.append(f"{ph}: could not read (HEIC? export as JPEG)"); continue
        phone = ph.parent.name if ph.parent != Path(photo_root) else "unknown"
        page, Hm, n = find_page(img, detector)
        if Hm is None or n < 3:      # with 2 markers the page can slide by a row, which swaps real and fake labels
            problems.append(f"{ph}: {n} kit markers found (need 3+): retake with all 4 corners in frame"); continue
        warped = cv2.warpPerspective(to_gray(img), Hm, (W, H), flags=cv2.INTER_CUBIC, borderValue=255)
        flat = (flatten_illumination(cv2.medianBlur(warped, 3)) * 255).astype(np.uint8)
        page_img = flat.copy()
        for x, y in BOXES:                          # blank markers and footer for whole-page scoring
            page_img[max(y - 20, 0):y + MARK + 20, max(x - 20, 0):x + MARK + 20] = 255
        page_img[H - 200:] = 255
        stem = f"{phone}_{ph.stem}"
        cv2.imwrite(str(OUT / "pages" / f"{stem}.png"), page_img)
        seen[page] += 1
        for k in lines_by_page[page]:
            x, y, w, h = k["rect"]
            crop = flat[max(y - PAD, 0):y + h + PAD, max(x - PAD, 0):x + w + PAD]
            line = ink_crop(crop)
            if line is None:
                problems.append(f"{ph}: page {page} row {k['row']} has no ink (glare? out of focus?)"); continue
            split = "val" if (k["split"] == "train" and page in VAL_PAGES) else k["split"]
            d = OUT / split / k["label"]; d.mkdir(parents=True, exist_ok=True)
            name = f"v6p{page:02d}r{k['row']:02d}_{stem}.png"
            cv2.imwrite(str(d / name), line)
            rows.append({"file": f"{split}/{k['label']}/{name}", "split": split, "label": k["label"], "kind": k["kind"],
                         "page": page, "row": k["row"], "phone": phone, "photo": str(ph), "markers": n, "src": k["src"]})
    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["file"]); wr.writeheader(); wr.writerows(rows)
    print(f"photos {len(photos)}, pages read {sum(seen.values())}, lines {len(rows)}")
    print("photos per page:", dict(sorted(seen.items())))
    missing = [p for p in range(1, 21) if p not in seen]
    if missing:
        print("pages with NO photo yet:", missing)
    print("by split/label:", dict(Counter((r["split"], r["label"]) for r in rows)))
    print("phones:", dict(Counter(r["phone"] for r in rows if r["row"] == 1)))
    for p in problems:
        print("PROBLEM", p)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/v6_photos", sys.argv[2] if len(sys.argv) > 2 else None)
