"""Blind internet test (docs/blind_test.md).

python scripts/blind_test.py score     tester: data/blind/items -> data/blind/verdicts.csv   (never opens the key)
python scripts/blind_test.py join      afterwards: verdicts + data/blind_key/key.csv -> results/blind_test.json

Written before the images were collected. Verdict of each tool for one image: "ai", "none" (no sign of AI) or "no verdict".
  app   the shipped app as it is: Detector.analyze (V1; black-and-white page path, or the line path on pure white)
  v9    page rule of v9_eval.py: mean of its lines >= the page threshold; fewer than 4 lines -> no verdict
  v9_any  the same, but images with 1-3 lines are judged with the stricter line threshold
The thresholds are read from results/v9_pages.json and are not touched."""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ITEMS, OUT, KEY = Path("data/blind/items"), Path("data/blind/verdicts.csv"), Path("data/blind_key/key.csv")
TOOLS = ("app", "v9", "v9_any")


def score():
    from hwsd.detector.infer import Detector
    from v8_eval import grey, page_lines
    app, v9 = Detector(), Detector("checkpoints/detector_v9.pt", "outputs/m13/metrics.json"); r = json.loads(Path("results/v9_pages.json").read_text())["models"]["v9"]
    tp, tl = r["page_threshold"], r["line_threshold"]; rows = []
    for f in sorted(ITEMS.iterdir()):
        img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if img is None:
            rows.append({"file": f.name, "error": "unreadable", **{t: "no verdict" for t in TOOLS}}); continue
        v = app.analyze(img, mode="binary"); ls = page_lines(grey(f)); s = float(np.mean([v9.score_line(x).score for x in ls])) if ls else None
        rows.append({"file": f.name, "error": "", "app_score": v.score, "app_path": v.path, "app": "no verdict" if v.score is None else "ai" if v.score >= app.threshold else "none",
                     "lines": len(ls), "v9_score": s, "v9": "no verdict" if len(ls) < 4 else "ai" if s >= tp else "none",
                     "v9_any": "no verdict" if not ls else "ai" if s >= (tp if len(ls) >= 4 else tl) else "none"})
    pd.DataFrame(rows).to_csv(OUT, index=False); print(len(rows), "images scored; page threshold", tp, "line threshold", tl); print(hashlib.sha256(OUT.read_bytes()).hexdigest())


def join():
    k = pd.read_csv(KEY, keep_default_na=False); v = pd.read_csv(OUT); d = k.merge(v, on="file", how="outer", validate="1:1", indicator=True)
    assert (d._merge == "both").all(), d[d._merge != "both"].file.tolist()
    out = {"key_sha256": hashlib.sha256(KEY.read_bytes()).hexdigest(), "images": d.label.value_counts().to_dict(), "tools": {}, "by_source": {}}
    for t in TOOLS:
        out["tools"][t] = {lab: g[t].value_counts().to_dict() for lab, g in d.groupby("label")}
        out["by_source"][t] = {f"{a}: {b}": g[t].value_counts().to_dict() for (a, b), g in d.groupby(["label", "source"])}
    out["tools_by_kind"] = {t: {f"{a} {b}": g[t].value_counts().to_dict() for (a, b), g in d.groupby(["label", "kind"])} for t in TOOLS}
    Path("results/blind_test.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
    print(d[(d.label == "real") & ((d.v9 == "ai") | (d.app == "ai") | (d.v9_any == "ai"))][["file", "source", "kind", "lines", "app_score", "v9_score"]].to_string())


if __name__ == "__main__":
    {"score": score, "join": join}[sys.argv[1]]()
