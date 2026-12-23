"""Compare detectors on every test set, the way the app scores (Detector.score_line /
.analyze, each model at its OWN validation-chosen 1%-FPR threshold).

python scripts/v2_compare.py --model v1   (or v2; results cached per model)
python scripts/v2_compare.py --table      (merge cached results into outputs/v2/compare.md)

Labelled line sets (real + fake): One-DM test, unseen fonts (group B), CONSTANT.
Real-only sets (every flag is a false positive):
  ahmad      : Ahmad's 356 lines
  gnhk_test  : GNHK *test* split (V2 trains on GNHK train split only) - pages + GT lines
  cvl        : CVL, texts 1-2 of every writer (scanned, 310 writers, never trained on)
  imgur5k    : IMGUR5K test images (phone photos from imgur, never trained on)
  friends    : pages from friends who agreed (local only, never committed)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from eval_gnhk import decode, gt_lines  # noqa: E402

from hwsd.detector.infer import Detector  # noqa: E402

MODELS = {"v1": ("checkpoints/detector_mix.pt", "outputs/m5/mix_metrics.json"),
          "v2": ("checkpoints/detector_v2.pt", "outputs/v2/metrics.json"),
          "v3": ("checkpoints/detector_v3.pt", "outputs/m7/metrics.json"),
          "v3b": ("checkpoints/detector_v3b.pt", "outputs/m7b/metrics.json"),
          "v3c": ("checkpoints/detector_v3c.pt", "outputs/m7c/metrics.json"),
          "v4": ("checkpoints/detector_v4.pt", "outputs/m8/metrics.json")}
OUT = Path("outputs/v2")


def line_scores(det, paths):
    return np.array([det.score_line(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)).score for p in paths])


LIMIT = 0


def labelled(det, root):
    r = sorted(Path(root, "real").glob("*.png")); f = sorted(Path(root, "fake").glob("*.png"))
    if LIMIT: r, f = r[:LIMIT * 5], f[:LIMIT * 5]
    sr, sf = line_scores(det, r), line_scores(det, f)
    y = np.r_[np.zeros(len(sr)), np.ones(len(sf))]
    return {"auc": float(roc_auc_score(y, np.r_[sr, sf])), "caught": float((sf >= det.threshold).mean()),
            "real_flagged": float((sr >= det.threshold).mean()), "n_real": len(sr), "n_fake": len(sf)}


def real_pages(det, imgs, with_lines=None):
    ps, ls = [], []
    for name, img, words in imgs:
        if img is None:
            continue
        v = det.analyze(img)
        ps.append(v.score or 0.0)   # None = no handwriting found, so nothing was flagged
        if words is not None:
            ls += [det.score_line(ln).score for _, _, ln in gt_lines(img, words)]
        else:
            ls += [r.score for r in v.lines]
    ps, ls = np.array(ps), np.array(ls)
    t = det.threshold
    return {"pages": len(ps), "pages_flagged": int((ps >= t).sum()), "pages_inconclusive": int(((ps >= t / 2) & (ps < t)).sum()),
            "lines": len(ls), "lines_flagged": int((ls >= t).sum()), "line_fp_rate": float((ls >= t).mean()) if len(ls) else None}


def gnhk_test():
    df = pd.read_parquet("data/gnhk/test-00000-of-00001.parquet")
    for _, row in df.iterrows():
        yield row["filename"], decode(row["image"]), json.loads(row["annotations"])


def files(globs):
    for g in globs:
        for p in sorted(Path().glob(g)):
            yield p.name, cv2.imread(str(p)), None


def run(model: str, limit: int) -> None:
    ckpt, metrics = MODELS[model]
    det = Detector(ckpt, metrics)
    res = {"model": model, "ckpt": ckpt, "threshold": det.threshold}
    t0 = time.time()
    lab = {"onedm_test": "data/m5_mix/test", "fonts_unseen": "data/m5_fontB/test", "constant": "data/m5_constant/test", "vatr": "data/m6_vatr/test"}
    for k, root in lab.items():
        res[k] = labelled(det, root); print(model, k, res[k], flush=True)
    s = line_scores(det, sorted(Path("data/real/ahmad").glob("*.png")))
    res["ahmad"] = {"lines": len(s), "lines_flagged": int((s >= det.threshold).sum())}
    def lim(it):
        for i, x in enumerate(it):
            if limit and i >= limit: break
            yield x
    res["gnhk_test"] = real_pages(det, lim(gnhk_test())); print(model, "gnhk_test", res["gnhk_test"], flush=True)
    res["cvl"] = real_pages(det, lim(files(["data/cvl/cvl-database-cropped-1-1/*-1-cropped.tif", "data/cvl/cvl-database-cropped-1-1/*-2-cropped.tif"]))); print(model, "cvl", res["cvl"], flush=True)
    res["imgur5k"] = real_pages(det, lim(files(["data/imgur5k/images/*.jpg"]))); print(model, "imgur5k", res["imgur5k"], flush=True)
    res["friends"] = real_pages(det, lim(files(["data/friends/*/pages/*.png"]))); print(model, "friends", res["friends"], flush=True)
    res["seconds"] = round(time.time() - t0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"compare_{model}{'_smoke' if limit else ''}.json").write_text(json.dumps(res, indent=2))
    print("COMPARE_DONE", model, res["seconds"], "s", flush=True)


def table() -> None:
    R = {m: json.loads((OUT / f"compare_{m}.json").read_text()) for m in ("v1", "v2", "v3", "v3b", "v3c", "v4") if (OUT / f"compare_{m}.json").exists()}
    pct = lambda x: f"{100 * x:.1f}%"
    rows = ["| Test set | Metric | " + " | ".join(m.upper() for m in R) + " |", "|---|---|" + "---|" * len(R)]
    for k, name in (("onedm_test", "One-DM test"), ("fonts_unseen", "Unseen fonts"), ("constant", "CONSTANT"), ("vatr", "VATr++")):
        rows.append(f"| {name} | AUC / caught / real flagged | " + " | ".join(f"{R[m][k]['auc']:.4f} / {pct(R[m][k]['caught'])} / {pct(R[m][k]['real_flagged'])}" for m in R) + " |")
    rows.append("| Ahmad 356 lines | lines flagged | " + " | ".join(str(R[m]["ahmad"]["lines_flagged"]) for m in R) + " |")
    for k, name in (("gnhk_test", "GNHK test (phone photos)"), ("cvl", "CVL (scans, 310 writers)"), ("imgur5k", "IMGUR5K test"), ("friends", "Friends")):
        rows.append(f"| {name} | pages flagged / lines flagged | " + " | ".join(f"{R[m][k]['pages_flagged']}/{R[m][k]['pages']} / {R[m][k]['lines_flagged']}/{R[m][k]['lines']}" for m in R) + " |")
    rows.append("| threshold | | " + " | ".join(f"{R[m]['threshold']:.4f}" for m in R) + " |")
    (OUT / "compare.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--limit", type=int, default=0, help="smoke test: N items per page set")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    LIMIT = a.limit
    if a.model:
        run(a.model, a.limit)
    if a.table:
        table()
