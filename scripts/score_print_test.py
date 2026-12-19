"""Score photos of the printed test sheet (scripts/make_print_test.py).

python scripts/score_print_test.py page1.jpg page2.jpg page3.jpg page4.jpg [--ckpt ... --metrics ...]
Photos must be given in page order. Lines found on each photo are matched to the key by
top-to-bottom order; if the splitter finds a different number of lines than were printed,
the page is reported and skipped rather than guessed.
"""
import argparse, json
from pathlib import Path
import cv2, numpy as np
from sklearn.metrics import roc_auc_score
from hwsd.detector.infer import Detector

ap = argparse.ArgumentParser(); ap.add_argument("photos", nargs="+")
ap.add_argument("--ckpt"); ap.add_argument("--metrics"); a = ap.parse_args()
det = Detector(a.ckpt, a.metrics)
key = json.loads(Path("outputs/print_test/key.json").read_text())
rows = []
for page_no, ph in enumerate(a.photos, 1):
    v = det.analyze(cv2.imread(ph))
    want = [k for k in key if k["page"] == page_no]
    if len(v.lines) != len(want):
        print(f"page {page_no}: found {len(v.lines)} lines, printed {len(want)} -> skipped"); continue
    for k, r in zip(want, v.lines):
        rows.append({**k, "score": r.score, "flagged": r.score >= det.threshold})
y = np.array([r["label"] == "fake" for r in rows]); s = np.array([r["score"] for r in rows])
out = {"threshold": det.threshold, "n": len(rows),
       "auc": float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None,
       "fakes_caught": float(np.mean([r["flagged"] for r in rows if r["label"] == "fake"])),
       "reals_flagged": float(np.mean([r["flagged"] for r in rows if r["label"] == "real"])),
       "by_kind": {k: float(np.mean([r["flagged"] for r in rows if r["kind"] == k])) for k in {r["kind"] for r in rows}}}
Path("outputs/print_test/result.json").write_text(json.dumps({"summary": out, "rows": rows}, indent=1))
print(json.dumps(out, indent=1))
