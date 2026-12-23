"""V6 print kit: real photographed training data for printed-and-photographed fakes.

python scripts/v6_make_kit.py

Why: in a real print test every printed AI line passed the shipped detector, and training on
*simulated* camera captures (V4, V5) did not fix it. V6 trains on real photos of printed lines.

What it makes (outputs/v6_kit/):
  v6_print_kit.pdf  20 US-Letter pages at 300 dpi, 12 lines per page.
                    Pages 1-16  TRAIN: IAM train-split writers (real) vs One-DM / font-A / VATr++
                                train fakes. Pages 15-16 are later used as validation.
                    Pages 17-20 TEST (held out, never trained on): IAM test-split writers vs
                                One-DM, CONSTANT, unseen font-B and VATr++ test fakes.
                    Half of every page is real handwriting, half AI, in shuffled order, so the
                    printer and camera are the same for both classes ("printed" alone means nothing).
  key.json          label, generator, source file and exact rectangle of every printed line.

Each page has four ArUco markers (DICT_4X4_250, ids 4*(page-1)+0..3, clockwise from top-left).
scripts/v6_ingest.py finds them in a photo, undoes the perspective and cuts every line out by
its known rectangle, so no line is lost to the line splitter and no label is guessed.
Lines already used in the Dec 21 print test are excluded.
"""
import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

OUT = Path("outputs/v6_kit")
W, H = 2550, 3300                 # US Letter at 300 dpi
MARK, MARK_OFF = 150, 75          # marker side and offset from the page edge (px)
TOP, BOTTOM, LEFT = 300, 300, 225
ROWS, LINE_H = 12, 130
GAP = (H - TOP - BOTTOM - ROWS * LINE_H) // (ROWS - 1)
MAX_W = W - 2 * LEFT
DICT = cv2.aruco.DICT_4X4_250


def marker_boxes():
    """Top-left corner of each marker, clockwise from top-left."""
    a, b = MARK_OFF, W - MARK_OFF - MARK
    c = H - MARK_OFF - MARK
    return [(a, a), (b, a), (b, c), (a, c)]


def pool(d, n, rng, used, pattern="*.png", keep=None):
    files = [p for p in sorted(Path(d).glob(pattern)) if str(p) not in used and (keep is None or keep(p))]
    if len(files) < n:
        raise SystemExit(f"{d}: need {n}, have {len(files)}")
    return rng.sample(files, n)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random("v6-kit")
    used = set()
    old_key = Path("outputs/print_test/key.json")
    if old_key.exists():
        used = {str(Path(k["src"])) for k in json.loads(old_key.read_text())}

    not_font = lambda p: not p.name.startswith("font_")
    is_font = lambda p: p.name.startswith("font_")
    train = ([("real", "real", p) for p in pool("data/m5_mix/train/real", 96, rng, used)]
             + [("fake", "onedm", p) for p in pool("data/m3/train/fake", 40, rng, used)]
             + [("fake", "font_a", p) for p in pool("data/m5_mix/train/fake", 28, rng, used, keep=is_font)]
             + [("fake", "vatr", p) for p in pool("data/m6_vatr/train/fake", 28, rng, used)])
    test = ([("real", "real", p) for p in pool("data/m5_mix/test/real", 24, rng, used)]
            + [("fake", "onedm", p) for p in pool("data/m5_mix/test/fake", 6, rng, used, keep=not_font)]
            + [("fake", "constant", p) for p in pool("data/m5_constant/test/fake", 6, rng, used)]
            + [("fake", "font_b", p) for p in pool("data/m5_fontB/test/fake", 6, rng, used)]
            + [("fake", "vatr", p) for p in pool("data/m6_vatr/test/fake", 6, rng, used)])

    def pages_of(items, n_pages):
        # Exactly 6 real + 6 fake per page, shuffled within the page.
        reals = [i for i in items if i[0] == "real"]; fakes = [i for i in items if i[0] == "fake"]
        rng.shuffle(reals); rng.shuffle(fakes)
        out = []
        for k in range(n_pages):
            pg = reals[6 * k:6 * k + 6] + fakes[6 * k:6 * k + 6]
            rng.shuffle(pg)
            out.append(pg)
        return out

    layout = [("train", pg) for pg in pages_of(train, 16)] + [("test", pg) for pg in pages_of(test, 4)]
    adict = cv2.aruco.getPredefinedDictionary(DICT)
    images, key = [], []
    for page_no, (split, items) in enumerate(layout, 1):
        page = np.full((H, W), 255, np.uint8)
        for c, (x, y) in enumerate(marker_boxes()):
            page[y:y + MARK, x:x + MARK] = cv2.aruco.generateImageMarker(adict, 4 * (page_no - 1) + c, MARK)
        cv2.putText(page, f"HWSD V6 kit - page {page_no} of {len(layout)}", (LEFT + 300, H - 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 2, cv2.LINE_AA)
        for row, (label, kind, p) in enumerate(items):
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            # Keep the aspect ratio: a line too wide for the page is shrunk evenly (shorter row),
            # never squeezed sideways, which would distort the handwriting.
            s = min(LINE_H / im.shape[0], MAX_W / im.shape[1])
            w, h = round(im.shape[1] * s), round(im.shape[0] * s)
            im = cv2.resize(im, (w, h), interpolation=cv2.INTER_CUBIC)
            y = TOP + row * (LINE_H + GAP) + (LINE_H - h) // 2
            page[y:y + h, LEFT:LEFT + w] = im
            key.append({"page": page_no, "row": row + 1, "split": split, "label": label, "kind": kind,
                        "src": str(p).replace("\\", "/"), "rect": [LEFT, y, w, h]})
        images.append(Image.fromarray(page))
    images[0].save(OUT / "v6_print_kit.pdf", save_all=True, append_images=images[1:], resolution=300)
    (OUT / "key.json").write_text(json.dumps({"page_size": [W, H], "marker": MARK, "marker_boxes": marker_boxes(),
                                              "dict": "DICT_4X4_250", "lines": key}, indent=1))
    for n in (1, 17):
        images[n - 1].convert("L").resize((W // 4, H // 4)).save(OUT / f"preview_page{n:02d}.png")
    print("pages", len(images), "lines", len(key),
          "train", sum(k["split"] == "train" for k in key), "test", sum(k["split"] == "test" for k in key))


if __name__ == "__main__":
    main()
