"""Kit test lines scored through the app's own line finding, next to the exact crops.

python scripts/kit_app_path.py v1 v6 [v7]

v6_gate.py scores the held-out kit lines from crops cut at their known printed position, while the
false alarms on real pages go through preprocess_photo_grey. A catch rate and a false-alarm rate must
come from the same path, so here the area around each printed line is cut from the straightened photo
and handed to preprocess_photo_grey, which has to find and cut the line itself. Lines it does not
find are counted, not scored as human. Writes results/kit_app_path.json."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from hwsd.detector.infer import Detector
from hwsd.preprocess.pipeline import preprocess_photo_grey

MODELS = {"v1": ("checkpoints/detector_mix.pt", "outputs/m5/mix_metrics.json"),
          "v6": ("checkpoints/detector_v6.pt", "outputs/m10/metrics.json"),
          "v7": ("checkpoints/detector_v7.pt", "outputs/m11/metrics.json")}


def main():
    key = json.loads(Path("outputs/v6_kit/key.json").read_text())
    rect = {(k["page"], k["row"]): k["rect"] for k in key["lines"]}
    man = pd.read_csv("data/v6_photo/manifest.csv", keep_default_na=False)
    man = man[man.split == "test"]
    out = {}
    for name in sys.argv[1:] or ["v1", "v6"]:
        det = Detector(*MODELS[name]); rows, missing = [], 0
        for _, m in man.iterrows():
            page = cv2.imread(f"data/v6_photo/pages/{m.phone}_{Path(m.photo).stem}.png", 0)
            x, y, w, h = rect[(m.page, m.row)]
            area = page[max(y - 30, 0):y + h + 30, max(x - 60, 0):x + w + 60]
            lines = [ln for ln in preprocess_photo_grey(area) if ln.shape[1] >= 64]
            if not lines:
                missing += 1; continue
            rows.append((m.label == "fake", np.mean([det.score_line(ln).score for ln in lines]),
                         det.score_line(cv2.imread(f"data/v6_photo/{m.file}", 0)).score))
        y, app, crop = map(np.array, zip(*rows)); y = y.astype(bool); t = det.threshold
        out[name] = {"lines": len(y), "not_found": missing, "validation_threshold": t,
                     "auc_app_path": round(roc_auc_score(y, app), 3), "auc_exact_crop": round(roc_auc_score(y, crop), 3),
                     "app_path": f"fakes {int((app[y] >= t).sum())}/{int(y.sum())}, real {int((app[~y] >= t).sum())}/{int((~y).sum())}",
                     "exact_crop": f"fakes {int((crop[y] >= t).sum())}/{int(y.sum())}, real {int((crop[~y] >= t).sum())}/{int((~y).sum())}"}
        print(name, out[name], flush=True)
    Path("results/kit_app_path.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
