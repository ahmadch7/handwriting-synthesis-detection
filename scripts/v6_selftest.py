"""Self-test for the V6 kit pipeline: fake 'phone photos' of every kit page, then check that
v6_ingest.py finds every page and cuts every line out of the right place.

python scripts/v6_selftest.py   -> writes data/v6_photos_selftest/, runs the ingest checks, prints PASS/FAIL
Not a substitute for real photos (the whole point of V6); it only tests the plumbing.
"""
import json
import random
import subprocess
import sys
from pathlib import Path

import cv2
import fitz
import numpy as np

ROOT = Path("data/v6_photos_selftest")
KEY = json.loads(Path("outputs/v6_kit/key.json").read_text())


def fake_photo(page, rng):
    h, w = page.shape
    ow, oh = 3024, 4032
    s = rng.uniform(0.70, 0.88) * min(ow / w, oh / h)
    cx, cy = ow / 2 + rng.uniform(-120, 120), oh / 2 + rng.uniform(-150, 150)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[cx + (x - w / 2) * s + rng.uniform(-110, 110), cy + (y - h / 2) * s + rng.uniform(-110, 110)]
                      for x, y in src])
    M = cv2.getPerspectiveTransform(src, dst)
    img = cv2.warpPerspective(page, M, (ow, oh), flags=cv2.INTER_LINEAR, borderValue=90)
    grad = np.linspace(rng.uniform(0.75, 0.9), 1.0, ow, dtype=np.float32)[None, :]
    img = np.clip(img.astype(np.float32) * grad + np.random.default_rng(rng.randrange(1 << 30)).normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.6, 1.4))
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf


def main():
    if "--check-only" in sys.argv:
        return check()
    rng = random.Random(0)
    doc = fitz.open("outputs/v6_kit/v6_print_kit.pdf")
    for phone in ("phoneA", "phoneB"):
        (ROOT / phone).mkdir(parents=True, exist_ok=True)
        for i, pg in enumerate(doc):
            pix = pg.get_pixmap(dpi=300, colorspace=fitz.csGRAY)
            page = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
            (ROOT / phone / f"IMG_{i + 1:04d}.jpg").write_bytes(fake_photo(page, rng).tobytes())
    r = subprocess.run([sys.executable, "scripts/v6_ingest.py", str(ROOT), "data/v6_photo_selftest"], capture_output=True, text=True)
    print(r.stdout[-2000:], r.stderr[-2000:])
    check()


def check():
    import pandas as pd
    sys.path.insert(0, "scripts")
    from v6_ingest import ink_crop
    man = pd.read_csv("data/v6_photo_selftest/manifest.csv", keep_default_na=False)
    expect = 2 * len(KEY["lines"])
    # Check each crop really is its source line: correlate with the source image at the same size.
    corr = []
    for _, m in man.iterrows():
        a = cv2.imread(str(Path("data/v6_photo_selftest") / m.file), 0).astype(np.float32)
        b = ink_crop(cv2.imread(m.src, 0)).astype(np.float32)   # source cut the same way
        # Thin strokes 1-2 px apart barely overlap, so compare blurred ink, allowing small shifts.
        # A 1-2 px difference in the ink box rescales the whole line, so match sizes first.
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
        a, b = cv2.GaussianBlur(255 - a, (0, 0), 3), cv2.GaussianBlur(255 - b, (0, 0), 3)
        best = max(np.corrcoef(a.ravel(), np.roll(np.roll(b, dx, 1), dy, 0).ravel())[0, 1]
                   for dx in range(-4, 5, 2) for dy in (-2, 0, 2))
        corr.append(best)
    corr = np.array(corr)
    ok = len(man) == expect and np.median(corr) > 0.8 and (corr > 0.5).mean() > 0.98
    print(f"lines {len(man)}/{expect}, crop-vs-source correlation median {np.median(corr):.3f}, "
          f"min {corr.min():.3f}, share > 0.5: {(corr > 0.5).mean():.3f}")
    print("SELFTEST", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
