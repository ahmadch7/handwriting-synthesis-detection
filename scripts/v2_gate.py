"""Text-line gate experiment: a line can only count toward an AI verdict if it has at least
MIN_BLOBS separate ink blobs (connected components, area >= 20 px at 64 px tall).
Underlines, single strokes and slices of giant letters (line-splitter failures on photos of
signs/marker text) have 1-2 blobs; real and generated 3-6 word lines have many.
Measures: how many fake test lines the gate would wrongly exclude, and which flagged real
lines it removes. Uses linescores.csv for the scores (no re-scoring)."""
import cv2, numpy as np, pandas as pd
from pathlib import Path
from hwsd.detector.lines import normalize_text_height
from hwsd.preprocess import preprocess_photo

def blobs(img):
    im = normalize_text_height(img)
    n, _, st, _ = cv2.connectedComponentsWithStats((im < 128).astype(np.uint8), connectivity=8)
    return int((st[1:, cv2.CC_STAT_AREA] >= 20).sum())

df = pd.read_csv("outputs/v2/linescores.csv", keep_default_na=False)
fk = []
for s, root in (("onedm_test", "data/m5_mix/test"), ("fonts_unseen", "data/m5_fontB/test"), ("constant", "data/m5_constant/test"), ("val_v2", "data/v2/val")):
    for p in sorted(Path(root, "fake").glob("*.png")):
        fk.append((s, blobs(cv2.imread(str(p), 0))))
fk = pd.DataFrame(fk, columns=["set", "blobs"])
for k in (2, 3, 4):
    print(f"MIN_BLOBS={k}: fake lines excluded:", {s: round(float((g.blobs < k).mean()), 4) for s, g in fk.groupby("set")})
for m, t in (("v1", 0.942900538444519), ("v2", 0.7977632284164429)):
    f = df[(df.label == 0) & (df.set != "val_v2") & ~df.set.isin(["onedm_test", "fonts_unseen", "constant"]) & (df[m] >= t)]
    res = []
    for _, r in f.iterrows():
        if r.set == "imgur5k":
            lines = preprocess_photo(cv2.imread(f"data/imgur5k/images/{r['item']}"))
            res.append((r["item"], r["line"], round(r[m], 3), blobs(lines[int(r["line"])])))
        else:
            res.append((r["item"], r["line"], round(r[m], 3), "n/a (gnhk GT)"))
    print(m, "flagged real lines (item, line, score, blobs):", res)
