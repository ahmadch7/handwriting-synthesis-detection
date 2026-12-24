"""V9 training data = V8's data + what V8 got wrong or never saw.

python scripts/v9_build.py      (after v8_fetch.py imgur_rest and diffbrush_driver.py for train and val)

  real  V8's one false alarm, and its highest calibration pages, were careful penmanship. IMGUR5K is full of it
        (pen and calligraphy forums), so V9 adds lines from about 2,600 more IMGUR5K train images. Half are drawn at
        random, half come from the images V8 finds most AI-like ("hard" examples). No test picture is involved.
  fake  DiffBrush, a diffusion model that writes whole lines. CONSTANT and Emuru stay test-only.
  both  the new pages are laid out more tightly (lines 0-60 px apart), because in V8 crowded or touching lines came
        almost only from real pages. IAM lines get the same tight pages, so tight spacing says nothing by itself.
The remaining new IMGUR5K images are added to the calibration pages."""
import hashlib
import random
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import v8_build as b
from hwsd.detector.infer import Detector

OUT, LOG = Path("data/v9"), Path("outputs/m13")


def main():
    LOG.mkdir(parents=True, exist_ok=True); shutil.rmtree(OUT, ignore_errors=True); shutil.copytree("data/v8", OUT)
    d = Path("data/imgur5k/images_train"); md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
    pool = [d / f"{i}.jpg" for i in Path("data/imgur5k/rest_ids.txt").read_text().split()]; pool = [p for p in pool if p.exists()]
    # no picture twice, and none that is already in V8's training or calibration
    seen = {md5(d / f"{i}.jpg") for i in Path("data/imgur5k/v8_ids.txt").read_text().split() if (d / f"{i}.jpg").exists()}; uniq = []
    for p in pool:
        h = md5(p)
        if h not in seen:
            seen.add(h); uniq.append(p)
    train, val, cal = uniq[:2600], uniq[2600:2800], uniq[2800:]
    (LOG / "imgur_calib2.txt").write_text("\n".join(p.name for p in cal)); print("new images", len(uniq), "train", len(train), "val", len(val), "calibration", len(cal), flush=True)

    det = Detector("checkpoints/detector_v8.pt", "outputs/m12/metrics.json")
    for split, pages, n in (("train", train, 2400), ("val", val, 240)):
        r = random.Random(f"v9-{split}"); cut = []
        with ThreadPoolExecutor(4) as ex:
            for p, ls in ex.map(lambda p: (p, [ln for ln in b.page_lines(cv2.imread(str(p), 0)) if ln.shape[1] >= b.MIN_W]), pages):
                if ls:
                    cut.append((float(np.mean([det.score_line(ln).score for ln in ls])), p, ls))
        cut.sort(key=lambda c: -c[0]); k = len(cut) // 5
        hard = [(p, j, ln) for _, p, ls in cut[:k] for j, ln in r.sample(list(enumerate(ls)), min(5, len(ls)))]
        easy = [(p, j, ln) for _, p, ls in cut[k:] for j, ln in r.sample(list(enumerate(ls)), min(3, len(ls)))]
        keep = r.sample(hard, min(n // 2, len(hard))); keep += r.sample(easy, min(n - len(keep), len(easy)))
        for p, j, ln in keep:
            cv2.imwrite(str(OUT / split / "real" / f"im2_{p.stem}_{j:02d}.png"), ln)
        print(split, "pages with lines", len(cut), "V8 page score at the 80% mark", round(cut[k][0], 3), "hard", min(n // 2, len(hard)), "kept", len(keep), flush=True)

        b.GAP = (0, 60)
        db = sorted(Path(f"data/m13_diffbrush/{split}/fake").glob("*.png")); iam = sorted(Path(f"data/m5_mix/{split}/real").glob("*.png"))
        b.via_pages(db, OUT / split / "fake", "diffbrush", f"v9-db-{split}")
        b.via_pages(random.Random("v9").sample(iam, len(iam) // 4), OUT / split / "real", "iamtight", f"v9-iam-{split}")
        others = {"mix": f"data/m5_mix/{split}/fake", "vatr": f"data/m6_vatr/{split}/fake", "db2": f"data/m13_diffbrush/{split}/fake"}
        for t, (tag, src) in enumerate(others.items()):                        # top the fakes up to the size of the real class
            short = len(list((OUT / split / "real").iterdir())) - len(list((OUT / split / "fake").iterdir())); fs = sorted(Path(src).glob("*.png"))
            if short > 25:
                b.via_pages(random.Random(f"v9-{tag}").sample(fs, min(len(fs), short // (3 - t))), OUT / split / "fake", f"t9{tag}", f"v9-top-{tag}-{split}")
        b.GAP = (25, 100)
    for s in ("train", "val", "test"):
        print(s, {lab: len(list((OUT / s / lab).iterdir())) for lab in ("real", "fake")}, flush=True)


if __name__ == "__main__":
    main()
