"""Grey-mode evaluation: every line of every set scored on its GREY pixels by several
models in one pass (Detector.analyze(..., mode="grey") / preprocess_photo_grey), cached to
outputs/grey/greyscores.csv so thresholds can be studied without re-running the GPU.

Sets (label 0 = real, 1 = AI):
  calib_gnhk_train : GNHK train split pages (phone photos) - the ONLY set used to pick thresholds
  gnhk_test, cvl, imgur5k, friends, ahmad_photos : real pages, never used to pick thresholds
  onedm / fonts_unseen / constant / vatr          : clean labelled line images (real + fake)
  sim_print                                       : simulated print + phone photo of 150 real + 200 fake lines
"""
import json, random, sys, time
from pathlib import Path
import cv2, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from hwsd.detector.infer import Detector
from hwsd.preprocess.pipeline import preprocess_photo_grey

MODELS = {"v1": ("checkpoints/detector_mix.pt", "outputs/m5/mix_metrics.json"),
          "v3b": ("checkpoints/detector_v3b.pt", "outputs/m7b/metrics.json"),
          "v4": ("checkpoints/detector_v4.pt", "outputs/m8/metrics.json")}
MODELS["v5"] = ("checkpoints/detector_v5.pt", "outputs/m9/metrics.json")
MODELS["v6"] = ("checkpoints/detector_v6.pt", "outputs/m10/metrics.json")
MODELS["v7"] = ("checkpoints/detector_v7.pt", "outputs/m11/metrics.json")
ONLY = sys.argv[1:] or list(MODELS)
D = {k: Detector(*MODELS[k]) for k in ONLY}
OUT = Path("outputs/grey"); TAG = "_".join(ONLY); OUT.mkdir(parents=True, exist_ok=True)
rows = []

def score_lines(set_, item, label, kind, lines):
    for i, ln in enumerate(lines):
        r = {"set": set_, "item": item, "line": i, "label": label, "kind": kind, "width": ln.shape[1]}
        for k, d in D.items():
            r[k] = d.score_line(ln).score
        rows.append(r)

def pages(set_, it, label=0, kind="real"):
    n = 0
    for name, img in it:
        if img is None: continue
        ls = preprocess_photo_grey(img)
        if not ls: ls = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img]
        score_lines(set_, name, label, kind, ls); n += 1
    print(set_, n, "pages", len(rows), "rows", round(time.time() - t0), "s", flush=True)

def parquet_pages(files):
    for f in files:
        df = pd.read_parquet(f)
        for _, r in df.iterrows():
            yield r["filename"], cv2.imdecode(np.frombuffer(r["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)

def files(globs):
    seen = set()
    for g in globs:
        for p in sorted(Path().glob(g)):
            if p in seen: continue      # Windows globs ignore case, so *.jpg and *.JPG both match
            seen.add(p)
            yield p.name, cv2.imread(str(p))

t0 = time.time()
for s, root in (("onedm", "data/m5_mix/test"), ("fonts_unseen", "data/m5_fontB/test"), ("constant", "data/m5_constant/test"), ("vatr", "data/m6_vatr/test")):
    for label, sub in ((0, "real"), (1, "fake")):
        for p in sorted(Path(root, sub).glob("*.png")):
            score_lines(s, p.name, label, "real" if label == 0 else s, [cv2.imread(str(p), 0)])
    print(s, len(rows), round(time.time() - t0), flush=True)
pd.DataFrame(rows).to_csv(OUT / f"greyscores_{TAG}.csv", index=False)
pages("calib_gnhk_train", parquet_pages(sorted(Path("data/gnhk").glob("train-*.parquet"))))
pd.DataFrame(rows).to_csv(OUT / f"greyscores_{TAG}.csv", index=False)
pages("gnhk_test", parquet_pages([Path("data/gnhk/test-00000-of-00001.parquet")]))
pages("cvl", files(["data/cvl/cvl-database-cropped-1-1/*-1-cropped.tif", "data/cvl/cvl-database-cropped-1-1/*-2-cropped.tif"]))
pd.DataFrame(rows).to_csv(OUT / f"greyscores_{TAG}.csv", index=False)
pages("imgur5k", files(["data/imgur5k/images/*.jpg"]))
pages("friends", files(["data/friends/*/pages/*.png"]))
pages("ahmad_photos", files(["data/raw_photos/*.jpg", "data/raw_photos/*.jpeg", "data/raw_photos/*.png", "data/raw_photos/*.JPG", "data/raw_photos/*.PNG"]))
pd.DataFrame(rows).to_csv(OUT / f"greyscores_{TAG}.csv", index=False)
# Simulated print + phone photo, same items/pages/camera as scripts/sim_rephoto.py
src = Path("scripts/sim_rephoto.py").read_text(encoding="utf-8")
g = {}
exec(src[:src.index("def grey_lines(img):")], g)
for pi in range(0, len(g["items"]), 10):
    chunk = g["items"][pi:pi + 10]; r = random.Random(f"photo-{pi}")
    pg, boxes = g["page_of"](chunk); photo, T = g["photograph"](pg, r)
    for (kind, p), box in zip(chunk, boxes):
        crop = g["crop_line"](photo, T, box)
        ls = preprocess_photo_grey(crop) or [crop]
        sc = {k: float(np.mean([d.score_line(x).score for x in ls])) for k, d in D.items()}
        rows.append({"set": "sim_print", "item": Path(p).name, "line": pi, "label": int(kind != "real"), "kind": kind, "width": 0, **sc})
print("sim_print done", round(time.time() - t0), flush=True)
pd.DataFrame(rows).to_csv(OUT / f"greyscores_{TAG}.csv", index=False)
print("GREY_EVAL_DONE", len(rows), round(time.time() - t0), "s", flush=True)