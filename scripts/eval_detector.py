"""Evaluate a trained detector on any {real,fake} folder, using the threshold that was
chosen on the M4 validation set (no re-tuning on the new data).

python scripts/eval_detector.py --data data/m5_font --split test --name font

Writes outputs/m5/<name>.json and a contact sheet of the worst mistakes.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from hwsd.detector.dataset import HandwritingDataset, collect_presplit
from hwsd.detector.model import build_detector
from hwsd.detector.train import predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--name", required=True)
    ap.add_argument("--ckpt", default="checkpoints/detector.pt")
    ap.add_argument("--m4-metrics", default="outputs/m4/metrics.json")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_detector(pretrained=False).to(device)
    model.load_state_dict(torch.load(a.ckpt, map_location=device, weights_only=True))
    thr = json.loads(Path(a.m4_metrics).read_text())["threshold_1pct_fpr_from_val"]

    samples = collect_presplit(a.data, a.split)
    dl = DataLoader(HandwritingDataset(samples, train=False), 64, num_workers=0)
    y, p = predict(model, dl, device)
    flagged = p >= thr
    res = {
        "data": a.data, "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()),
        "auc": float(roc_auc_score(y, p)),
        "threshold_from_m4_val": thr,
        "fpr": float(flagged[y == 0].mean()), "tpr": float(flagged[y == 1].mean()),
        "fake_score_median": float(np.median(p[y == 1])),
        "real_score_median": float(np.median(p[y == 0])),
    }
    out = Path("outputs/m5")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.name}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    # Worst mistakes: fakes with the lowest scores and reals with the highest.
    fake_idx = [i for i in np.argsort(p) if y[i] == 1][:6]
    real_idx = [i for i in np.argsort(-p) if y[i] == 0][:6]
    rows = []
    for i in fake_idx + real_idx:
        im = cv2.imread(str(samples[i][0]), cv2.IMREAD_GRAYSCALE)[:, :700]
        im = np.pad(im, ((4, 4), (150, 700 - im.shape[1])), constant_values=255)
        tag = f"{'FAKE' if y[i] else 'REAL'} {p[i]:.2f}"
        cv2.putText(im, tag, (4, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 1)
        rows.append(im)
    cv2.imwrite(str(out / f"{a.name}_mistakes.png"), np.vstack(rows))


if __name__ == "__main__":
    main()
