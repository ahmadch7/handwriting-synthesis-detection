"""How often does the shipped model (V1) flag a photo of ONE real handwritten line?

python scripts/line_crop_check.py      -> outputs/m12/line_crops.csv (local) and a printed summary

A short, wide image skips the black-and-white cleanup and is scored on its grey pixels (Detector.analyze, demo
findLines). The published "0 of 200" used clean lines only. A code review on Dec 24, 2026 found that two real lines,
slightly blurred, were flagged. Here every line of real photos and scans is cropped the way a person would crop it
(raw pixels, a margin around the ink, at most 200 px tall) and scored exactly like an upload, with two image-quality
measures, so that a guard can be chosen on calibration pages and checked on test pages."""
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from hwsd.detector.infer import Detector
from hwsd.detector.lines import normalize_text_height, on_white_paper
from hwsd.preprocess.pipeline import binarize, estimate_skew_deg
from v8_eval import folder, gnhk


def raw_line_crops(gray, k, r):
    b = binarize(gray); a = estimate_skew_deg(b); h, w = gray.shape
    if abs(a) >= 0.3:
        m = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        b = cv2.warpAffine(b, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=255); gray = cv2.warpAffine(gray, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    t = (b < 128).sum(1) > max(1, int(0.01 * w)); e = np.flatnonzero(np.diff(np.r_[0, t.astype(int), 0])); out = []
    for y0, y1 in zip(e[::2], e[1::2]):
        if y1 - y0 < 12:
            continue
        xs = np.flatnonzero((b[y0:y1] < 128).any(0)); p = max(4, (y1 - y0) // 6)
        c = gray[max(y0 - p, 0):y1 + p, max(xs[0] - p, 0):xs[-1] + p]
        if c.shape[0] > 200:
            c = cv2.resize(c, None, fx=200 / c.shape[0], fy=200 / c.shape[0], interpolation=cv2.INTER_AREA)
        if c.shape[1] / c.shape[0] > 4:
            out.append(c)
    return r.sample(out, min(k, len(out)))


def quality(line):
    """(paper tone, sharpness) of a line at the 64 px the model sees. Sharpness: the steepest 1% of horizontal steps
    divided by the ink-to-paper contrast, so pen darkness does not matter."""
    x = normalize_text_height(line).astype(np.float32); paper, ink = np.percentile(x, 75), np.percentile(x, 1)
    return float(paper), float(np.percentile(np.abs(np.diff(x, axis=1)), 99) / max(paper - ink, 1))


def main():
    half = set(Path("outputs/m11/calib_pages.txt").read_text().split("\n")); cal = set(Path("outputs/m12/imgur_calib.txt").read_text().split("\n"))
    cvl = lambda k: [x for x in folder("data/cvl/cvl-database-cropped-1-1", ("*.tif",)) if x[0][:4] in set(Path(f"outputs/m12/cvl_{k}.txt").read_text().split("\n"))]
    some = lambda xs, n: random.Random("crops").sample(list(xs), min(n, len(list(xs)))) if n else list(xs)
    sets = {"cal_gnhk": gnhk("train-*.parquet", half), "cal_imgur": some([x for x in folder("data/imgur5k/images_train") if x[0] in cal], 600), "cal_cvl": some(cvl("calib"), 120),
            "gnhk_test": gnhk("test-*.parquet"), "imgur_test": folder("data/imgur5k/images"), "cvl_test": some(cvl("test"), 200),
            "lab_records": folder("data/labrecords/pages"), "exam_essays": folder("data/ewcce/pages"), "school_notebooks": folder("data/school_en/images")}
    D = Detector(); rows = []

    def put(s, item, ln):
        p, q = quality(ln); rows.append({"set": s, "item": item, "score": D.score_line(ln).score, "paper": p, "sharp": q, "judged": on_white_paper(ln)})
    for s, d in {"ai_val_mix": "data/m5_mix/val/fake", "ai_val_vatr": "data/m6_vatr/val/fake", "ai_onedm": "data/m5_mix/test/fake", "ai_fonts_unseen": "data/m5_fontB/test/fake",
                 "ai_constant": "data/m5_constant/test/fake", "iam_test": "data/m5_mix/test/real"}.items():
        for p in some(sorted(Path(d).glob("*.png")), 300):
            put(s, p.name, cv2.imread(str(p), 0))
    for s, items in sets.items():
        r = random.Random(s)
        with ThreadPoolExecutor(3) as ex:
            for item, crops in ex.map(lambda it: (it[0], raw_line_crops(it[1](), 4, r)), items):
                for c in crops:
                    put(s, item, c)
        print(s, len(rows), flush=True)
    pd.DataFrame(rows).to_csv("outputs/m12/line_crops.csv", index=False)
    d = pd.DataFrame(rows)
    for s, g in d.groupby("set", sort=False):
        f = g[g.score >= D.threshold]
        print(f"{s:18s} lines {len(g):5d}  flagged {len(f):4d} ({100 * len(f) / len(g):.1f}%)  after the white-paper check {int(f.judged.sum())}  paper p5/p50 {g.paper.quantile(.05):.0f}/{g.paper.median():.0f}  sharp p5/p50/p95 {g.sharp.quantile(.05):.2f}/{g.sharp.median():.2f}/{g.sharp.quantile(.95):.2f}")
    t = d[d.set.isin(["gnhk_test", "imgur_test", "cvl_test", "lab_records", "exam_essays", "school_notebooks"])]; f = t[t.score >= D.threshold]
    print(f"TEST {len(t)} real lines, flagged {len(f)}, after the check {int(f.judged.sum())}")


if __name__ == "__main__":
    main()
