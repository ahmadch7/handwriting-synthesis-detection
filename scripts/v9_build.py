"""V9 training data = V8's data + what V8 got wrong or never saw.

python scripts/v9_build.py      (after v8_fetch.py imgur_rest and diffbrush_driver.py for train and val)

  real  V8's one false alarm, and its highest calibration pages, were careful penmanship. IMGUR5K is full of it
        (pen and calligraphy forums), so V9 adds lines from about 2,600 more IMGUR5K train images. Half are drawn at
        random, half come from the images V8 finds most AI-like ("hard" examples). No test picture is involved.
  fake  DiffBrush, a diffusion model that writes whole lines. CONSTANT and Emuru stay test-only.
  both  about 500 IAM lines and 500 DiffBrush lines are laid out so tightly that some touch and get cut as one block,
        because in V8 such blocks came almost only from real pages.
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

TIGHT = (-35, 60)
OUT, LOG = Path("data/v9"), Path("outputs/m13")


def dhash(p):
    """256-bit fingerprint that survives resizing and recompression: web photos get reposted."""
    m = cv2.imread(str(p), 0)
    if m is None:
        return None
    m = cv2.resize(m, (17, 16), interpolation=cv2.INTER_AREA).astype(int); return (m[:, 1:] > m[:, :-1]).ravel()


def near(ps, others, limit=12):
    """The pictures in ps that look the same as one in others."""
    a = [(p, h) for p in ps if (h := dhash(p)) is not None]; b_ = np.array([h for p in others if (h := dhash(p)) is not None])
    return {p for p, h in a if (b_ != h).sum(1).min() <= limit}


def check_inputs():
    """Find missing or broken data now, not after training."""
    need = {"data/m13_diffbrush/train/fake": 1500, "data/m13_diffbrush/val/fake": 140, "data/m13_diffbrush/test/fake": 400, "data/m14_emuru/test/fake": 400,
            "data/imgur5k/images_val": 710, "data/labrecords2/pages": 200}
    for f, n in need.items():
        got = len([p for p in Path(f).iterdir() if p.suffix.lower() in (".png", ".jpg")]); print(f, got, flush=True); assert got >= n, f"{f}: {got} < {n}"
    for f in need:
        if "fake" in f:
            bad = [p.name for p in Path(f).glob("*.png") if (cv2.imread(str(p), 0) < 128).mean() > 0.5]; assert not bad, f"black images in {f}: {bad[:5]}"


def main():
    check_inputs()
    LOG.mkdir(parents=True, exist_ok=True); shutil.rmtree(OUT, ignore_errors=True); shutil.copytree("data/v8", OUT)
    d = Path("data/imgur5k/images_train"); md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
    pool = [d / f"{i}.jpg" for i in Path("data/imgur5k/rest_ids.txt").read_text().split()]; pool = [p for p in pool if p.exists()]
    # no picture twice, and none that is already in V8's training or calibration
    seen = {md5(d / f"{i}.jpg") for i in Path("data/imgur5k/v8_ids.txt").read_text().split() if (d / f"{i}.jpg").exists()}; uniq = []
    for p in pool:
        h = md5(p)
        if h not in seen:
            seen.add(h); uniq.append(p)
    tests = sorted(Path("data/imgur5k/images").glob("*.jpg")) + sorted(Path("data/imgur5k/images_val").glob("*.jpg")); rep = near(uniq, tests)
    uniq = [p for p in uniq if p not in rep]
    # The new test set must not hold a repost of anything V8's data (part of V9's data) contains.
    old = [d / f"{i}.jpg" for i in Path("data/imgur5k/v8_ids.txt").read_text().split()]
    drop = near(sorted(Path("data/imgur5k/images_val").glob("*.jpg")), [p for p in old if p.exists()])
    (LOG / "val_drop.txt").write_text("\n".join(p.name for p in drop)); print("reposts dropped: pool", len(rep), "new test set", len(drop), flush=True)
    train, val, cal = uniq[:2600], uniq[2600:2800], uniq[2800:]
    (LOG / "imgur_calib2.txt").write_text("\n".join(p.name for p in cal)); print("new images", len(uniq), "train", len(train), "val", len(val), "calibration", len(cal), flush=True)

    det = Detector("checkpoints/detector_v8.pt", "outputs/m12/metrics.json")
    for split, pages, n in (("train", train, 2400), ("val", val, 240)):
        r = random.Random(f"v9-{split}"); cut = []
        def lines(p):
            m = cv2.imread(str(p), 0)
            return p, [] if m is None else [ln for ln in b.page_lines(m) if ln.shape[1] >= b.MIN_W]
        with ThreadPoolExecutor(4) as ex:
            for p, ls in ex.map(lines, pages):
                if ls:
                    cut.append((float(np.mean([det.score_line(ln).score for ln in ls])), p, ls))
        cut.sort(key=lambda c: -c[0]); k = len(cut) // 5
        hard = [(p, j, ln) for _, p, ls in cut[:k] for j, ln in r.sample(list(enumerate(ls)), min(5, len(ls)))]
        easy = [(p, j, ln) for _, p, ls in cut[k:] for j, ln in r.sample(list(enumerate(ls)), min(3, len(ls)))]
        keep = r.sample(hard, min(n // 2, len(hard))); keep += r.sample(easy, min(n - len(keep), len(easy)))
        for p, j, ln in keep:
            cv2.imwrite(str(OUT / split / "real" / f"im2_{p.stem}_{j:02d}.png"), ln)
        print(split, "pages with lines", len(cut), "V8 page score at the 80% mark", round(cut[k][0], 3), "hard", min(n // 2, len(hard)), "kept", len(keep), flush=True)

        db = sorted(Path(f"data/m13_diffbrush/{split}/fake").glob("*.png")); iam = sorted(Path(f"data/m5_mix/{split}/real").glob("*.png"))
        k = len(iam) // 4; random.Random("v9").shuffle(db)
        b.GAP = TIGHT
        b.via_pages(db[:k], OUT / split / "fake", "dbtight", f"v9-dbt-{split}")
        b.via_pages(random.Random("v9").sample(iam, k), OUT / split / "real", "iamtight", f"v9-iam-{split}")
        b.GAP = (25, 100)
        b.via_pages(db[k:], OUT / split / "fake", "diffbrush", f"v9-db-{split}")
        others = {"mix": f"data/m5_mix/{split}/fake", "vatr": f"data/m6_vatr/{split}/fake", "db2": f"data/m13_diffbrush/{split}/fake"}
        for t, (tag, src) in enumerate(others.items()):                        # top the fakes up to the size of the real class
            short = len(list((OUT / split / "real").iterdir())) - len(list((OUT / split / "fake").iterdir())); fs = sorted(Path(src).glob("*.png"))
            if short > 25:
                b.via_pages(random.Random(f"v9-{tag}").sample(fs, min(len(fs), short // (3 - t))), OUT / split / "fake", f"t9{tag}", f"v9-top-{tag}-{split}")
    for s in ("train", "val", "test"):
        print(s, {lab: len(list((OUT / s / lab).iterdir())) for lab in ("real", "fake")}, flush=True)


if __name__ == "__main__":
    main()
