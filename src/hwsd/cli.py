"""Command-line detector: is this handwriting AI-generated?

    hwsd-detect photo.jpg                     # human-readable report
    hwsd-detect a.png b.jpg --json            # machine-readable (used by the Claude skill)
    hwsd-detect photo.jpg --heatmap-dir out   # also save Grad-CAM heatmaps per line

Accepts a photo/scan of a page (lines are found automatically) or a single line crop.
The verdict uses the threshold chosen on validation so that at most ~1% of real
handwriting was flagged. It is a statistical signal, not proof.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hwsd-detect", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", help="image files (jpg/png/...)")
    ap.add_argument("--json", action="store_true", help="print one JSON object per run")
    ap.add_argument("--heatmap-dir", help="save per-line Grad-CAM overlays here")
    ap.add_argument("--ckpt", help="detector weights (default: bundled)")
    ap.add_argument("--metrics", help="metrics JSON holding the threshold (needed with --ckpt)")
    ap.add_argument("--threshold", type=float, help="flagging threshold, instead of --metrics")
    a = ap.parse_args(argv)

    from .detector.infer import Detector, overlay  # import the model only when used

    try:
        det = Detector(a.ckpt, a.metrics, threshold=a.threshold)
    except FileNotFoundError as e:
        ap.error(str(e))
    results = []
    for n, path in enumerate(a.images):
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)   # keep transparency; analyze() puts it on white
        if img is None:
            results.append({"image": path, "error": "could not read image"})
            continue
        try:
            v = det.analyze(img)
        except (ValueError, cv2.error) as e:      # one bad file must not lose the others
            results.append({"image": path, "error": str(e)})
            continue
        heatmaps = []
        blurred = v.path == "page-blurred"         # line scores of a blurred page must not be read as a hint
        if a.heatmap_dir and not blurred:
            out = Path(a.heatmap_dir)
            out.mkdir(parents=True, exist_ok=True)
            for i, r in enumerate(v.lines):
                same = sum(Path(p).stem == Path(path).stem for p in a.images) > 1
                hp = out / f"{Path(path).stem}{f'_{n + 1}' if same else ''}_line{i + 1:02d}.png"
                cv2.imwrite(str(hp), cv2.cvtColor(overlay(r), cv2.COLOR_RGB2BGR))
                heatmaps.append(str(hp))
        results.append({
            "image": path,
            "verdict": v.label,
            "score": None if v.score is None else round(v.score, 4),
            "threshold": round(v.threshold, 4),
            "scored_as": v.path,
            "note": v.note,
            "n_lines": len(v.lines),
            "line_scores": [] if blurred else [round(r.score, 4) for r in v.lines],
            "heatmaps": heatmaps,
        })

    if a.json:
        print(json.dumps({
            "detector": Path(det.ckpt).name,
            "note": "Statistical signal, not proof. A low score never proves that a person wrote it.",
            "results": results,
        }, indent=2))
    else:
        for r in results:
            if "error" in r:
                print(f"{r['image']}: ERROR {r['error']}")
                continue
            score = "" if r["score"] is None else f"  score {r['score']:.3f} (threshold {r['threshold']:.3f}, {r['n_lines']} lines)"
            print(f"{r['image']}: {r['verdict']}{score}\n  {r['note']}")
    return 1 if any("error" in r for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
