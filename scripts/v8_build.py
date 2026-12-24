"""V8 training data: every line, real or fake, is cut out of a page by the app's own code.

python scripts/v8_build.py            (after v8_fetch.py imgur)

Two lessons from V7:
  1. Its threshold was set on phone photos only, and 22 of the 23 real pages it wrongly flagged were scans or
     web photos. V8 trains on AND calibrates on all three kinds, with separate pages for each job.
  2. Its real photo lines were cut by the app but its fakes were neat ready-made crops, and through the app's own
     line finding it caught 8 of 24 printed fakes instead of 15. "Cut by the app" must not mean "human". So IAM
     lines and fakes are first laid out on pages (clean, scanned or photographed, some on ruled paper) and then
     cut by page_lines(), the same function that cuts real pages.

Who goes where (fixed seeds, no page or CVL writer in two roles):
              train + val                            calibration (threshold only)       test
  GNHK        V7's half of the train split           V7's other half (258 pages)        test split
  IMGUR5K     first 700 train-split images           next 1,500                         test split
  CVL         100 writers                            70 writers                         the other 140 writers
Known limits: GNHK lines come from V7's build (same cutter, slivers not dropped); some One-DM fakes copy styles from
GNHK calibration pages, which can only push the threshold up; composed lines never touch each other, so merged or
crowded lines come almost only from real pages; real paper texture exists only in the real class (except the kit).
Lists are written to outputs/m12/*.txt and read by v8_eval.py.
"""
import hashlib
import json
import random
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from hwsd.preprocess.pipeline import preprocess_photo_grey

OUT, LOG = Path("data/v8"), Path("outputs/m12")
MIN_W = 128
GAP = (25, 100)      # white space between composed lines, px
CVL = Path("data/cvl/cvl-database-cropped-1-1")


def page_lines(img, min_w=96):
    """The V8 page path: grey lines, without slivers and tiny fragments."""
    return [ln for ln in preprocess_photo_grey(img, drop_slivers=True) if ln.shape[1] >= min_w]


def compose(ims, r):
    """Lay ready-made lines out on one page, about the size they have on a real scan or photo."""
    s = r.uniform(1.3, 2.6)
    ims = [cv2.resize(m, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC) for m in ims]
    m, gap = r.randint(70, 220), r.randint(*GAP)
    W = max(i.shape[1] for i in ims) + 2 * m + 60
    H = 2 * m + sum(i.shape[0] + gap for i in ims)
    page = np.full((H, W), 255, np.uint8); y = m; ruled = r.random() < 0.4; tone = r.randint(150, 220)
    for im in ims:
        x = m + r.randint(0, 60); h, w = im.shape
        if ruled:
            cv2.line(page, (0, y + int(0.78 * h)), (W, y + int(0.78 * h)), tone, r.randint(1, 3))
        page[y:y + h, x:x + w] = np.minimum(page[y:y + h, x:x + w], im); y += h + gap
    return page


def capture(page, r):
    """Clean export, scan, scanner app (contrast pushed up) or phone photo. Same odds for both classes."""
    k = r.random(); H, W = page.shape; nr = np.random.default_rng(r.randrange(1 << 30))
    if k < 0.25:
        return page
    img = page.astype(np.float32)
    if k < 0.60:
        img = cv2.GaussianBlur(img, (0, 0), r.uniform(0.3, 1.0)) * r.uniform(0.9, 1.0) + nr.normal(0, r.uniform(0.5, 3), img.shape)
        if k > 0.45:
            lo, hi = r.uniform(10, 70), r.uniform(190, 235); img = (img - lo) * 255 / (hi - lo)
    else:
        d = 0.025 * W; j = lambda: r.uniform(0, d)
        P = cv2.getPerspectiveTransform(np.float32([[0, 0], [W, 0], [W, H], [0, H]]),
                                        np.float32([[j(), j()], [W - j(), j()], [W - j(), H - j()], [j(), H - j()]]))
        img = cv2.warpPerspective(page, P, (W, H), borderValue=235).astype(np.float32)
        img = cv2.GaussianBlur(img, (0, 0), r.uniform(0.5, 1.7))
        img *= np.linspace(r.uniform(0.7, 1.0), r.uniform(0.7, 1.0), W)[None, :] * np.linspace(r.uniform(0.8, 1.0), r.uniform(0.8, 1.0), H)[:, None]
        img += nr.normal(0, r.uniform(1, 5), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    f = r.uniform(0.55, 1.0)
    img = cv2.resize(img, (round(W * f), round(H * f)), interpolation=cv2.INTER_AREA)
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, r.randint(65, 95)])[1], 0)


def via_pages(files, out, tag, seed):
    """files -> pages of 5-12 lines -> capture -> page_lines -> png."""
    r = random.Random(seed); files = list(files); r.shuffle(files); jobs = []
    while files:
        k = r.randint(5, 12); jobs.append((len(jobs), files[:k], r.randrange(1 << 30))); files = files[k:]

    def work(job):
        i, fs, sd = job; q = random.Random(sd)
        ls = [ln for ln in page_lines(capture(compose([cv2.imread(str(f), 0) for f in fs], q), q)) if ln.shape[1] >= MIN_W]
        for j, ln in enumerate(ls):
            cv2.imwrite(str(out / f"{tag}_{i:04d}_{j:02d}.png"), ln)
        return len(ls), len(fs)
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(work, jobs))
    print(f"  {tag}: {sum(g[1] for g in got)} lines on {len(jobs)} pages -> {sum(g[0] for g in got)} cut", flush=True)


def real_pages(items, out, tag, per_page, cap, seed):
    r = random.Random(seed)

    def work(it):
        img = it[1]()
        return [] if img is None else [ln for ln in page_lines(img) if ln.shape[1] >= MIN_W]
    with ThreadPoolExecutor(4) as ex:
        cut = list(ex.map(work, items))
    keep = [(n, j, ln) for (n, _), ls in zip(items, cut) for j, ln in r.sample(list(enumerate(ls)), min(per_page, len(ls)))]
    keep = r.sample(keep, min(cap, len(keep)))
    for n, j, ln in keep:
        cv2.imwrite(str(out / f"{tag}_{Path(n).stem}_{j:02d}.png"), ln)
    print(f"  {tag}: {len(items)} pages -> {len(keep)} lines", flush=True)


def reader(p):
    return p.name, lambda: cv2.imread(str(p), 0)


def main():
    shutil.rmtree(OUT, ignore_errors=True); LOG.mkdir(parents=True, exist_ok=True)
    for s in ("train", "val", "test"):
        for lab in ("real", "fake"):
            (OUT / s / lab).mkdir(parents=True)

    ids = [i for i in Path("data/imgur5k/v8_ids.txt").read_text().split()]
    have = lambda xs: [Path(f"data/imgur5k/images_train/{i}.jpg") for i in xs if Path(f"data/imgur5k/images_train/{i}.jpg").exists()]
    im_train, im_cal = have(ids[:700]), have(ids[700:])
    md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()          # some pictures were posted twice under two ids
    seen = {md5(p) for p in im_train}; im_cal = [p for p in im_cal if md5(p) not in seen]
    writers = sorted({p.name[:4] for p in CVL.glob("*.tif")}); assert len(writers) == 310, len(writers)
    random.Random("v8-cvl").shuffle(writers)
    cw = {"train": writers[:85], "val": writers[85:100], "calib": writers[100:170], "test": writers[170:]}
    (LOG / "imgur_calib.txt").write_text("\n".join(p.name for p in im_cal))
    for k in ("calib", "test"):
        (LOG / f"cvl_{k}.txt").write_text("\n".join(sorted(cw[k])))
    cvl = lambda k: [reader(p) for w in sorted(cw[k]) for p in sorted(CVL.glob(f"{w}-*.tif"))]

    man = pd.read_csv("data/v6_photo/manifest.csv", keep_default_na=False)
    rect = {(k["page"], k["row"]): k["rect"] for k in json.loads(Path("outputs/v6_kit/key.json").read_text())["lines"]}
    font = lambda split: sorted(Path(f"data/m5_mix/{split}/fake").glob("font_*.png"))
    for split, n_im, n_cvl in (("train", 1200, 1000), ("val", 170, 150)):
        print(split, flush=True); real, fake = OUT / split / "real", OUT / split / "fake"
        via_pages(sorted(Path(f"data/m5_mix/{split}/real").glob("*.png")), real, "iam", f"v8-iam-{split}")
        gn = sorted(Path(f"data/v7/{split}/real").glob("gnhk_*.png"))          # already cut by the app from V7's half
        for p in gn:
            shutil.copy2(p, real / p.name)
        print("  gnhk", len(gn))
        cutoff = round(0.88 * len(im_train))
        real_pages([reader(p) for p in (im_train[:cutoff] if split == "train" else im_train[cutoff:])], real, "imgur", 5, n_im, f"v8-im-{split}")
        real_pages(cvl(split), real, "cvl", 3, n_cvl, f"v8-cvl-{split}")

        vatr = sorted(Path(f"data/m6_vatr/{split}/fake").glob("*.png"))
        via_pages(sorted(Path(f"data/m5_mix/{split}/fake").glob("*.png")), fake, "mix", f"v8-mix-{split}")
        via_pages(sorted(Path(f"data/v2_new/{split}/fake").glob("*.png")), fake, "gn1dm", f"v8-gn-{split}")
        via_pages(vatr, fake, "vatr", f"v8-vatr-{split}")
        for _, m in man[man.split == split].iterrows():                         # printed kit, cut again by the app's code
            page = cv2.imread(f"data/v6_photo/pages/{m.phone}_{Path(m.photo).stem}.png", 0); x, y, w, h = rect[(m.page, m.row)]
            for j, ln in enumerate(page_lines(page[max(y - 30, 0):y + h + 30, max(x - 60, 0):x + w + 60])):
                if ln.shape[1] >= MIN_W:
                    for d in range(3 if split == "train" else 1):
                        cv2.imwrite(str(OUT / split / m.label / f"kit{m.page:02d}{m.row:02d}_{m.phone}_{j}_d{d}.png"), ln)
        # Balance the classes with second, differently captured pages of the rarer generators.
        k = 0
        while (short := len(list(real.iterdir())) - len(list(fake.iterdir()))) > 25 and k < 6:
            pool = vatr if k % 2 else font(split)
            via_pages(random.Random(f"v8-top{k}").sample(pool, min(short, len(pool))), fake, f"top{k}", f"v8-top{k}-{split}"); k += 1
    for p in Path("data/v6_photo/test").rglob("*.png"):                         # only for the trainer's log line
        shutil.copy2(p, OUT / "test" / p.parent.name / p.name)
    for s in ("train", "val", "test"):
        print(s, {lab: len(list((OUT / s / lab).iterdir())) for lab in ("real", "fake")}, flush=True)


if __name__ == "__main__":
    main()
