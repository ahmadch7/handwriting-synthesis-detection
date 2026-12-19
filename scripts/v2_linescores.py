"""Score every line of every V2 test/val set with BOTH detectors in one pass, so threshold
and short-line-rule experiments become table maths (outputs/v2/linescores.csv).

Columns: set, item, line, label (0 real / 1 fake), width (px at 64 px tall, after
normalisation = how long the line is), v1, v2 (P(synthetic)).
Also saves outputs/v2/top_real_v2.png: the highest-scoring REAL lines under V2, with
Grad-CAM, for a human to look at.
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from eval_gnhk import decode, gt_lines  # noqa: E402

from hwsd.detector.infer import Detector, overlay  # noqa: E402
from hwsd.preprocess import preprocess_photo  # noqa: E402

D1 = Detector("checkpoints/detector_mix.pt", "outputs/m5/mix_metrics.json")
D2 = Detector("checkpoints/detector_v2.pt", "outputs/v2/metrics.json")
rows, worst = [], []


def score(set_, item, line_no, label, img):
    r1, r2 = D1.score_line(img), D2.score_line(img)
    rows.append({"set": set_, "item": item, "line": line_no, "label": label,
                 "width": r2.image.shape[1], "v1": r1.score, "v2": r2.score})
    if label == 0:
        worst.append((r2.score, f"{set_}/{item}/{line_no}", r2))
        worst.sort(key=lambda w: -w[0])
        del worst[12:]


def folder(set_, root):
    for label, sub in ((0, "real"), (1, "fake")):
        for p in sorted(Path(root, sub).glob("*.png")):
            score(set_, p.name, 0, label, cv2.imread(str(p), cv2.IMREAD_GRAYSCALE))


def pages(set_, it):
    for name, img, words in it:
        if img is None:
            continue
        lines = [ln for _, _, ln in gt_lines(img, words)] if words is not None else \
            (preprocess_photo(img) or [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)])
        for k, ln in enumerate(lines):
            score(set_, name, k, 0, ln)


def files(globs):
    for g in globs:
        for p in sorted(Path().glob(g)):
            yield p.name, cv2.imread(str(p)), None


t0 = time.time()
for s, root in (("val_v2", "data/v2/val"), ("onedm_test", "data/m5_mix/test"),
                ("fonts_unseen", "data/m5_fontB/test"), ("constant", "data/m5_constant/test")):
    folder(s, root); print(s, len(rows), round(time.time() - t0), flush=True)
for p in sorted(Path("data/real/ahmad").glob("*.png")):
    score("ahmad", p.name, 0, 0, cv2.imread(str(p), cv2.IMREAD_GRAYSCALE))
df = pd.read_parquet("data/gnhk/test-00000-of-00001.parquet")
pages("gnhk_test", ((r["filename"], decode(r["image"]), json.loads(r["annotations"])) for _, r in df.iterrows()))
print("gnhk", len(rows), round(time.time() - t0), flush=True)
pages("cvl", files(["data/cvl/cvl-database-cropped-1-1/*-1-cropped.tif", "data/cvl/cvl-database-cropped-1-1/*-2-cropped.tif"]))
pages("imgur5k", files(["data/imgur5k/images/*.jpg"]))
pages("friends", files(["data/friends/*/pages/*.png"]))
pd.DataFrame(rows).to_csv("outputs/v2/linescores.csv", index=False)
sheet = []
for s, name, r in worst:
    im = overlay(r)[:, :900]
    im = cv2.copyMakeBorder(im, 22, 4, 0, 900 - im.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(im, f"{name}  v2 {s:.3f}  w={r.image.shape[1]}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    sheet.append(im)
cv2.imwrite("outputs/v2/top_real_v2.png", cv2.cvtColor(np.vstack(sheet), cv2.COLOR_RGB2BGR))
print("LINESCORES_DONE", len(rows), round(time.time() - t0), "s", flush=True)
