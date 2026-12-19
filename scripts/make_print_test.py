"""Print-and-rephotograph test sheet.

40 lines (20 real IAM test lines, 20 fakes: 10 One-DM, 5 CONSTANT, 5 unseen fonts), shuffled,
one per row with wide gaps so the line splitter separates them, 10 rows per US-Letter page
at 300 dpi. No numbers or headers are printed (they would become "lines" themselves);
row order top-to-bottom is the key, saved to outputs/print_test/key.json (not printed).
After printing, photograph each page flat; score with scripts/score_print_test.py.
"""
import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

OUT = Path("outputs/print_test"); OUT.mkdir(parents=True, exist_ok=True)
rng = random.Random("print-test")
pick = lambda d, n: [(p, d.split("/")[1]) for p in rng.sample(sorted(Path(d).glob("*.png")), n)]
real = [(p, "real") for p, _ in pick("data/m5_mix/test/real", 20)]
fake = [(p, "onedm") for p, _ in pick("data/m5_mix/test/fake", 10)] + \
       [(p, "constant") for p, _ in pick("data/m5_constant/test/fake", 5)] + \
       [(p, "font") for p, _ in pick("data/m5_fontB/test/fake", 5)]
items = real + fake
rng.shuffle(items)
W, H, LINE_H, GAP, MARGIN = 2550, 3300, 130, 170, 225
pages, key = [], []
for start in range(0, len(items), 10):
    page = np.full((H, W), 255, np.uint8)
    y = MARGIN
    for k, (p, kind) in enumerate(items[start:start + 10]):
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        w = round(im.shape[1] * LINE_H / im.shape[0])
        if w > W - 2 * MARGIN:
            w = W - 2 * MARGIN
        im = cv2.resize(im, (w, LINE_H), interpolation=cv2.INTER_CUBIC)
        page[y:y + LINE_H, MARGIN:MARGIN + w] = im
        key.append({"page": start // 10 + 1, "row": k + 1, "label": "real" if kind == "real" else "fake",
                    "kind": kind, "src": str(p)})
        y += LINE_H + GAP
    pages.append(Image.fromarray(page))
pages[0].save(OUT / "print_test.pdf", save_all=True, append_images=pages[1:], resolution=300)
(OUT / "key.json").write_text(json.dumps(key, indent=1))
print("pages", len(pages), "lines", len(key))
