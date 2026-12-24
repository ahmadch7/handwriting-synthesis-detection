"""V2 baseline: how often does the current detector flag REAL handwriting from strangers?

GNHK (GoodNotes Handwriting Kollection, Lee et al., ICDAR 2021, CC BY 4.0) is 687
phone photos of real English handwritten notes from several world regions. None of
it was seen in training (the detector's real class is IAM + Ahmad's notes), so every
"AI-generated" verdict here is a false positive.

Two views, because they answer different questions:
  pages : the whole photo through Detector.analyze(), exactly what the app/CLI does.
          = "what a teacher would see". Includes our line splitter's mistakes.
  lines : handwritten words of each GNHK line (type 'H', grouped by line_idx), cut
          out with the dataset's own polygons, everything else masked to paper,
          then the same binarize -> crop -> height normalisation as training.
          = "is the classifier itself fooled", with line splitting taken out.

Source: hf.co/datasets/radhakrishnadeshpande/gnhk-pagelevel (repackaged GNHK with
the original JSON annotations kept unchanged).

Usage: python scripts/eval_gnhk.py [--limit N]
Writes outputs/v2_gnhk/{pages.csv, lines.csv, summary.json, top_flagged.png}
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from hwsd.detector.infer import Detector, overlay
from hwsd.preprocess.pipeline import binarize, crop_to_ink, normalize_height

DATA = Path("data/gnhk")
OUT = Path("outputs/v2_gnhk")


def decode(img_field) -> np.ndarray:
    buf = np.frombuffer(img_field["bytes"], np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def gt_lines(page_bgr: np.ndarray, words: list[dict]) -> list[tuple[int, int, np.ndarray]]:
    """Handwritten lines cut out with GNHK's own word polygons.

    Returns (line_idx, n_words, line_image). Masking outside the polygons stops a
    slanted line's bounding box from picking up strokes of the lines above/below.
    """
    binary = binarize(page_bgr)
    out = []
    by_line: dict[int, list[np.ndarray]] = {}
    for w in words:
        if w.get("type") != "H":
            continue  # printed text is not handwriting; skip it
        p = w["polygon"]
        poly = np.array([[p["x0"], p["y0"]], [p["x1"], p["y1"]],
                         [p["x2"], p["y2"]], [p["x3"], p["y3"]]], np.int32)
        by_line.setdefault(int(w["line_idx"]), []).append(poly)
    for idx, polys in sorted(by_line.items()):
        mask = np.zeros(binary.shape, np.uint8)
        cv2.fillPoly(mask, polys, 255)
        mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))  # polygons are tight; keep stroke ends
        line = np.where(mask > 0, binary, 255).astype(np.uint8)
        x, y, w, h = cv2.boundingRect(np.vstack(polys))
        line = crop_to_ink(line[max(y - 6, 0): y + h + 6, max(x - 6, 0): x + w + 6])
        if line.shape[0] < 10 or line.shape[1] < 40 or (line < 128).mean() < 0.005:
            continue  # empty or a single tiny mark: nothing for the detector to judge
        out.append((idx, len(polys), normalize_height(line)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    det = Detector()
    thr = det.threshold
    print(f"detector {det.ckpt}  threshold {thr:.4f}", flush=True)

    frames = []
    for f in sorted(DATA.glob("*.parquet")):
        df = pd.read_parquet(f)
        df["split"] = f.name.split("-")[0]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    if args.limit:
        df = df.head(args.limit)

    pages, lines, keep = [], [], []
    t0 = time.time()
    for i, row in df.iterrows():
        img = decode(row["image"])
        region = row["filename"].split("_")[1] if row["filename"].count("_") >= 2 else "?"
        v = det.analyze(img, mode="binary")   # the app up to 0.4.0
        pages.append({"filename": row["filename"], "split": row["split"], "region": region,
                      "score": v.score or 0.0, "label": v.label, "n_lines_found": len(v.lines)})
        for idx, nw, ln in gt_lines(img, json.loads(row["annotations"])):
            r = det.score_line(ln)
            lines.append({"filename": row["filename"], "region": region, "line_idx": idx,
                          "n_words": nw, "width": ln.shape[1], "score": r.score})
            keep.append((r.score, row["filename"], idx, r))
            keep = sorted(keep, key=lambda k: -k[0])[:12]  # only hold the worst few in memory
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(df)} pages  {time.time() - t0:.0f}s", flush=True)

    P, L = pd.DataFrame(pages), pd.DataFrame(lines)
    P.to_csv(OUT / "pages.csv", index=False)
    L.to_csv(OUT / "lines.csv", index=False)

    def rates(s: pd.Series) -> dict:
        return {"n": int(len(s)), "flagged_ai": float((s >= thr).mean()),
                "inconclusive": float(((s >= thr / 2) & (s < thr)).mean()),
                "median_score": float(s.median()), "p95_score": float(s.quantile(0.95))}

    summary = {
        "detector": det.ckpt, "threshold": thr,
        "pages": rates(P.score), "lines": rates(L.score),
        "lines_by_region": {k: rates(g.score) for k, g in L.groupby("region")},
        "pages_by_region": {k: rates(g.score) for k, g in P.groupby("region")},
        "seconds": time.time() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("pages", "lines")}, indent=2))

    # Sheet of the highest-scoring real lines with Grad-CAM, for a human to look at.
    rows = []
    for s, fn, idx, r in keep:
        im = overlay(r)[:, :900]
        im = cv2.copyMakeBorder(im, 22, 4, 0, 900 - im.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(im, f"{fn} line {idx}  score {s:.3f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        rows.append(im)
    if rows:
        cv2.imwrite(str(OUT / "top_flagged.png"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
