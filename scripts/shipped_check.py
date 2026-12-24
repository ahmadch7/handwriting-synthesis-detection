"""Run the installed package (default settings, ONNX weights) exactly as a user would on the blind internet images and on the
60 highest-scoring real test pages, to check that shipping V9 did not change its verdicts. Needs the private test images."""
import json
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from hwsd.detector.infer import Detector  # noqa: E402

ROOT = {"imgur_val": "data/imgur5k/images_val", "imgur_test": "data/imgur5k/images", "lab_records": "data/labrecords/pages",
        "lab_records2": "data/labrecords2/pages", "exam_essays": "data/ewcce/pages", "school_notebooks": "data/school_en/images"}

d = Detector(); word = lambda v: "no verdict" if v.score is None else "ai" if v.score >= v.threshold else "none"
key = pd.read_csv("data/blind_key/key.csv", keep_default_na=False).set_index("file").label; old = pd.read_csv("data/blind/verdicts.csv").set_index("file")
b = pd.DataFrame([{"file": f, "label": key[f], "path": (v := d.analyze(cv2.imread(f"data/blind/items/{f}", cv2.IMREAD_UNCHANGED))).path, "score": v.score, "verdict": word(v)} for f in key.index])
b["before"] = [old.v9[f] for f in b.file]
print(pd.crosstab([b.label, b.path], b.verdict)); print("page verdicts that changed:\n", b[b.path.isin(["page", "page-short"]) & (b.verdict != b.before)].to_string(), flush=True)

s = pd.read_csv("outputs/m13/scores.csv"); s = s[(s.line >= 0) & s.set.isin(ROOT)]
g = s.groupby(["set", "item"]).v9.agg(["mean", "size"]).reset_index(); g = g[g["size"] >= 4].nlargest(60, "mean")
r = []
for _, x in g.iterrows():
    v = d.analyze(cv2.imread(str(Path(ROOT[x["set"]]) / x["item"]), cv2.IMREAD_UNCHANGED)); r.append({"set": x["set"], "eval": x["mean"], "shipped": v.score, "verdict": word(v)})
r = pd.DataFrame(r); print(r.head(12).to_string()); print("largest change", (r.shipped - r["eval"]).abs().max(), "highest shipped", r.shipped.max(), r.verdict.value_counts().to_dict())
Path("results/shipped_check.json").write_text(json.dumps({"blind": {f"{a} {p}": h.verdict.value_counts().to_dict() for (a, p), h in b.groupby(["label", "path"])},
    "real_top60": {"highest_in_test": float(r["eval"].max()), "highest_shipped": float(r.shipped.max()), "verdicts": r.verdict.value_counts().to_dict()}}, indent=1))
