"""python tests/browser/blur_make.py OUT_DIR [IMAGE ...]   test pictures and what the Python package says about them (for blur_check.mjs)"""
import json, sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image
sys.path[:0] = ["src", "scripts", "tests"]
from hwsd.detector.infer import Detector  # noqa: E402
from hwsd.detector.lines import page_sharpness  # noqa: E402
from test_v18_letters import page  # noqa: E402

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); blur = lambda g, s: cv2.GaussianBlur(g, (0, 0), s) if s else g; g = page(bent=.1)
pics = {f"drawn_{s}": blur(g, s) for s in (0, 1, 1.5, 2, 3)}; pics["blank"] = np.full((800, 700), 250, np.uint8)
for i, f in enumerate(sys.argv[2:]):
    for s in (0, 1, 1.5, 2): pics[f"extra{i}_{s}"] = blur(cv2.imread(f, 0), s)
det, want = Detector("src/hwsd/weights/detector_mix.onnx", "src/hwsd/weights/detector_mix.json"), {}
det._page_model = "not loaded"
for n, im in pics.items():
    cv2.imwrite(str(out / f"{n}.png"), im); v = det.analyze(im, kind="page"); want[f"{n}.png"] = {"label": v.label, "score": v.score, "sharp": page_sharpness([r.image for r in v.lines]) if len(v.lines) >= 4 else None}
assert want["drawn_3.png"]["label"] == "Too blurred to judge" and want["drawn_1.5.png"]["label"] == "No evidence either way"      # one blurred page that V9 would flag, one that it would not
a, b = (Image.fromarray(pics[k]) for k in ("drawn_0", "drawn_3")); a.save(out / "mixed.pdf", save_all=True, append_images=[b], resolution=150); b.save(out / "blurred.pdf", resolution=150)
want["mixed.pdf"] = {"label": want["drawn_0.png"]["label"], "note": "Too blurred to judge, so not counted: page 2."}; want["blurred.pdf"] = {"label": "Too blurred to judge"}
(out / "expected.json").write_text(json.dumps(want, indent=1)); print(len(want), "files")
