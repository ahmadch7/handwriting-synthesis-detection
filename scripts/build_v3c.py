"""V3c: same data as V3 (One-DM + fonts A + VATr++), but every REAL training/validation
line is degraded so that real and fake lines have the same sharpness distribution.

Why: the extended shortcut audit (scripts/shortcut_check.py, sharpness + hf_ratio) showed
real IAM lines are much sharper than every kind of fake (variance of the Laplacian, median
~1,390 vs 305-930), so "sharp = human / blurry = AI" was free to learn. V3 learned it and
flagged blurry real photos; V3b fixed it by blurring everything at random, which also
destroyed the fine generator artefacts and cost catch rate.

Here only the reals change: for each real line, draw a target sharpness from the fake
lines of the same split, then shrink-and-regrow the real line (INTER_AREA down, INTER_CUBIC
up) by the factor that gets closest to the target. Fakes are untouched. Test sets are not
touched either (they are copied from data/m7_v3 / used as-is elsewhere).
"""
import json, random, shutil
from pathlib import Path
import cv2, numpy as np
from hwsd.detector.lines import normalize_text_height

SRC, OUT = Path("data/m7_v3"), Path("data/m7_v3c")

def sharp(im):
    return cv2.Laplacian(normalize_text_height(im), cv2.CV_64F).var()

def degrade(im, f):
    h, w = im.shape
    small = cv2.resize(im, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)

def match(im, target):
    if sharp(im) <= target:
        return im, 1.0
    lo, hi, best = 0.2, 1.0, (im, 1.0, abs(sharp(im) - target))
    for _ in range(9):  # sharpness rises with f: bisect
        f = (lo + hi) / 2; d = degrade(im, f); s = sharp(d)
        if abs(s - target) < best[2]: best = (d, f, abs(s - target))
        if s > target: hi = f
        else: lo = f
    return best[0], best[1]

if OUT.exists(): shutil.rmtree(OUT)
shutil.copytree(SRC, OUT)
report = {}
for split in ("train", "val"):
    rng = random.Random(f"v3c-{split}")
    fake_s = [sharp(cv2.imread(str(p), 0)) for p in sorted((OUT / split / "fake").glob("*.png"))]
    reals = sorted((OUT / split / "real").glob("*.png"))
    before, after, fs = [], [], []
    for p in reals:
        im = cv2.imread(str(p), 0); before.append(sharp(im))
        d, f = match(im, rng.choice(fake_s)); cv2.imwrite(str(p), d)
        after.append(sharp(d)); fs.append(f)
    q = lambda v: [int(np.percentile(v, x)) for x in (10, 25, 50, 75, 90)]
    report[split] = {"fake": q(fake_s), "real_before": q(before), "real_after": q(after),
                     "scale_factor_median": float(np.median(fs)), "untouched": float(np.mean(np.array(fs) == 1.0))}
    print(split, report[split], flush=True)
Path("outputs/m7c").mkdir(parents=True, exist_ok=True)
Path("outputs/m7c/build.json").write_text(json.dumps(report, indent=2))
print("V3C_BUILD_DONE")
