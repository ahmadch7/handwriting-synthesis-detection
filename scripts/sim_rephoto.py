"""Simulated print-and-rephotograph test (no printer needed).

Real IAM test lines and fakes (One-DM, CONSTANT, VATr++, held-out fonts) are laid out
10 per page like scripts/make_print_test.py, then the page is "photographed": slight
perspective warp, defocus blur, uneven lighting, paper/sensor noise, downscale to a
phone-ish resolution and JPEG compression. Each page then goes through the app path.

Two scoring modes:
  binarised : what the app does today - Detector.analyze(page): lines are cut from the
              binarised page, so every line the model sees is crisp black-on-white.
  grey      : find the lines the same way, but score the GREY pixels of each line
              (illumination-flattened, paper-whitened), which is what the detector was
              trained on.
Lines are matched to the layout key by top-to-bottom order; pages where the splitter
finds a different number of lines are skipped and counted.
"""
import json, random
from pathlib import Path
import cv2, numpy as np
from sklearn.metrics import roc_auc_score
from hwsd.detector.infer import Detector
from hwsd.generator.base import whiten_background
from hwsd.preprocess.pipeline import binarize, flatten_illumination, estimate_skew_deg, crop_to_ink, normalize_height

rng = random.Random("sim-rephoto")
SETS = {"real": "data/m5_mix/test/real", "onedm": "data/m5_mix/test/fake", "constant": "data/m5_constant/test/fake",
        "vatr": "data/m6_vatr/test/fake", "font": "data/m5_fontB/test/fake"}
N = {"real": 150, "onedm": 50, "constant": 50, "vatr": 50, "font": 50}
items = [(k, p) for k, n in N.items() for p in rng.sample(sorted(Path(SETS[k]).glob("*.png")), n)]
rng.shuffle(items)

def page_of(chunk):
    """Lay out up to 10 lines; also return each line's box on the page."""
    W, H, LH, GAP, M = 2550, 3300, 130, 170, 225
    pg = np.full((H, W), 255, np.uint8); y = M; boxes = []
    for _, p in chunk:
        im = cv2.imread(str(p), 0); w = min(round(im.shape[1] * LH / im.shape[0]), W - 2 * M)
        pg[y:y + LH, M:M + w] = cv2.resize(im, (w, LH), interpolation=cv2.INTER_CUBIC)
        boxes.append((M, y, M + w, y + LH)); y += LH + GAP
    return pg, boxes

def crop_line(photo, T, box, pad=45):
    """Cut one printed line out of the photo (its box mapped through the camera transform)."""
    x0, y0, x1, y1 = box
    pts = cv2.perspectiveTransform(np.float32([[[x0, y0]], [[x1, y0]], [[x1, y1]], [[x0, y1]]]), T).reshape(-1, 2)
    h, w = photo.shape
    a, b = max(int(pts[:, 0].min()) - pad, 0), min(int(pts[:, 0].max()) + pad, w)
    c, d = max(int(pts[:, 1].min()) - pad, 0), min(int(pts[:, 1].max()) + pad, h)
    return photo[c:d, a:b]

def photograph(pg, r):
    """Returns the simulated phone photo and the 3x3 map from page to photo pixels."""
    H, W = pg.shape
    d = 0.03 * W
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = np.float32([[r.uniform(0, d), r.uniform(0, d)], [W - r.uniform(0, d), r.uniform(0, d)],
                      [W - r.uniform(0, d), H - r.uniform(0, d)], [r.uniform(0, d), H - r.uniform(0, d)]])
    P = cv2.getPerspectiveTransform(src, dst)
    img = cv2.warpPerspective(pg, P, (W, H), borderValue=235).astype(np.float32)
    img = cv2.GaussianBlur(img, (0, 0), r.uniform(0.8, 1.8))                      # defocus
    gx = np.linspace(r.uniform(0.75, 0.95), r.uniform(0.95, 1.05), W)[None, :]     # uneven light
    gy = np.linspace(r.uniform(0.85, 1.0), r.uniform(0.9, 1.05), H)[:, None]
    img = img * gx * gy * r.uniform(0.85, 0.97) + np.random.default_rng(r.randrange(1 << 30)).normal(0, 4, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    sc = r.uniform(0.55, 0.8)                                                       # phone resolution
    img = cv2.resize(img, (round(W * sc), round(H * sc)), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, r.randint(75, 92)])
    return cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE), np.diag([sc, sc, 1.0]) @ P

def grey_lines(img):
    """Same line finding as the app, but return grey crops instead of binarised ones."""
    binary = binarize(img)
    ang = estimate_skew_deg(binary)
    h, w = img.shape[:2]
    flat = (flatten_illumination(cv2.medianBlur(img, 3)) * 255).astype(np.uint8)
    if abs(ang) >= 0.3:
        m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        binary = cv2.warpAffine(binary, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=255)
        flat = cv2.warpAffine(flat, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
    is_text = (binary < 128).sum(axis=1) > max(1, int(0.01 * w))
    spans, start, gap = [], None, 0
    for y, t in enumerate(is_text):
        if t:
            start = y if start is None else start; gap = 0
        elif start is not None:
            gap += 1
            if gap >= 3:
                end = y - gap + 1
                if end - start >= 8: spans.append((start, end))
                start, gap = None, 0
    if start is not None and len(is_text) - start >= 8: spans.append((start, len(is_text)))
    out = []
    for a, b in spans:
        ys, xs = np.where(binary[a:b] < 128)
        if not len(xs): continue
        y0, y1 = max(a + ys.min() - 4, 0), min(a + ys.max() + 5, h); x0, x1 = max(xs.min() - 4, 0), min(xs.max() + 5, w)
        out.append(whiten_background(normalize_height(flat[y0:y1, x0:x1])))
    if out:
        med = float(np.median([o.shape[0] for o in out]))
        out = [o for o in out if o.shape[1] / o.shape[0] < 60]
    return out

# Until Dec 23, 2026 this used analyze(crop), which treats short, wide crops as ready-made lines and
# skipped the cleanup for 50-84% of them. The first published "binarised" numbers were wrong (README).
import sys
CK = sys.argv[1:3] if len(sys.argv) > 2 else [None, None]
TAG = sys.argv[3] if len(sys.argv) > 3 else 'v1'
det = Detector(*CK)
rows = []
for pi in range(0, len(items), 10):
    chunk = items[pi:pi + 10]; r = random.Random(f"photo-{pi}")
    pg, boxes = page_of(chunk)
    photo, T = photograph(pg, r)
    for (kind, p), box in zip(chunk, boxes):
        crop = crop_line(photo, T, box)
        # binarised = the app's own path on this crop (binarise, split, score, mean over found lines)
        b = det.analyze(crop, kind="page").score or 0.0   # kind="page": never skip the cleanup
        g = grey_lines(crop)
        gs = float(np.mean([det.score_line(x).score for x in g])) if g else b
        rows.append({"mode": "binarised", "kind": kind, "score": b})
        rows.append({"mode": "grey", "kind": kind, "score": gs})
    if pi == 0: cv2.imwrite("outputs/sim_rephoto_example.jpg", photo)
skipped = 0
# Same lines scored directly (no print/photo) for reference
direct = {k: [det.score_line(cv2.imread(str(p), 0)).score for kk, p in items if kk == k] for k in N}
t = det.threshold
res = {"threshold": t, "pages": len(items) // 10, "lines": len(items)}
for mode in ("binarised", "grey"):
    R = [x for x in rows if x["mode"] == mode]
    res[mode] = {k: round(float(np.mean([x["score"] >= t for x in R if x["kind"] == k])), 4) for k in N if any(x["kind"] == k for x in R)}
    y = [x["kind"] != "real" for x in R]; s = [x["score"] for x in R]
    res[mode]["auc"] = round(float(roc_auc_score(y, s)), 4) if 0 < sum(y) < len(y) else None
    res[mode]["n_lines"] = len(R)
res["direct"] = {k: round(float(np.mean(np.array(v) >= t)), 4) for k, v in direct.items()}
Path(f"outputs/sim_rephoto_{TAG}.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=1))