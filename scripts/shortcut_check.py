"""Can trivial image statistics tell real from fake? If yes, the dataset leaks.

python scripts/shortcut_check.py --data data/m3

Fits a logistic regression on 8 hand-picked statistics (no pixels, no CNN) on the
train split and reports test AUC. Interpretation:
  ~0.5      no easy shortcut; a high CNN score has to come from the handwriting itself
  0.5-0.7   mild leak; note it in the write-up
  > 0.8     the dataset gives the answer away; fix data generation before training
Also prints which single statistic leaks most, so it's clear what to fix.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

NAMES = ["width", "mean", "std", "ink_frac", "ink_median", "paper_255_frac",
         "ink_rows_frac", "edge_density",
         # Image-quality statistics, added after V3: two generators (VATr++ at 32 px,
         # blurred fonts) were much softer than real scans, the detector learned
         # "blurry = AI", and the 8 original statistics could not see it.
         "sharpness", "hf_ratio"]


NORMALIZE = False


def features(path: Path) -> list[float]:
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if NORMALIZE:  # same text-height normalisation the detector's loader applies
        from hwsd.detector.dataset import normalize_text_height
        im = normalize_text_height(im)
    ink = im < 128
    edges = cv2.Canny(im, 50, 150) > 0
    sharp = cv2.Laplacian(im, cv2.CV_64F).var()          # variance of the Laplacian
    h, w = im.shape                                         # detail lost by a 2x down/up round trip
    rt = cv2.resize(cv2.resize(im, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA),
                    (w, h), interpolation=cv2.INTER_LINEAR)
    hf = float(np.abs(im.astype(np.float32) - rt).mean()) / (float(im.std()) + 1e-6)
    return [im.shape[1], im.mean(), im.std(), ink.mean(),
            float(np.median(im[ink])) if ink.any() else 255.0,
            (im == 255).mean(), ink.any(axis=1).mean(), edges.mean(), sharp, hf]


def load(root: Path, split: str):
    X, y = [], []
    for label, sub in ((0, "real"), (1, "fake")):
        for p in sorted((root / split / sub).glob("*.png")):
            X.append(features(p))
            y.append(label)
    return np.array(X), np.array(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/m3")
    ap.add_argument("--eval-split", default="test",
                    help="split to report on; use val when test has fewer generators than training")
    ap.add_argument("--normalize", action="store_true",
                    help="apply the detector loader's text-height normalisation first")
    ap.add_argument("--max-auc", type=float, help="stop (exit 1) if the simple statistics separate the classes better than this")
    a = ap.parse_args()
    global NORMALIZE
    NORMALIZE = a.normalize
    root = Path(a.data)
    Xtr, ytr = load(root, "train")
    Xte, yte = load(root, a.eval_split)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=1000).fit(sc.transform(Xtr), ytr)
    auc = roc_auc_score(yte, clf.predict_proba(sc.transform(Xte))[:, 1])
    print(f"train {len(ytr)}  test {len(yte)}")
    print(f"ALL {len(NAMES)} STATS -> {a.eval_split} AUC {auc:.3f}")
    print("single statistic AUC (0.5 = useless, far from 0.5 = leaks):")
    for i, n in enumerate(NAMES):
        a1 = roc_auc_score(yte, Xte[:, i])
        print(f"  {n:15s} {a1:.3f}   real mean {Xte[yte == 0, i].mean():8.3f}   "
              f"fake mean {Xte[yte == 1, i].mean():8.3f}")
    if a.max_auc and auc > a.max_auc:
        raise SystemExit(f"shortcut: AUC {auc:.3f} is above the limit {a.max_auc}")


if __name__ == "__main__":
    main()
