"""Second blind internet test (docs/blind_test.md). The tester runs `score` without the key; `join` runs once, afterwards.

Tools: live = the released package as it is (V9 pages, V1 clean lines); v10 = the same, but pages are read with the new line
finder and scored by V10 with the threshold from its own calibration (results/v10_pages.json)."""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ITEMS, OUT, KEY = Path("data/blind2/items"), Path("data/blind2/verdicts.csv"), Path("data/blind2_key/key.csv")
KEY_SHA = "06761dfd9435840bbecf15398440eaecf5bc0f66e5d8e93e10864990e03d6feb"      # published before V10 was trained
TOOLS = ("live", "v10")


def score():
    assert not OUT.exists(), "already scored: the verdicts are locked"
    from hwsd.detector.infer import Detector
    from hwsd.preprocess import page_lines
    from v10_build import grey
    live, v10 = Detector(), Detector("checkpoints/detector_v10.pt", "outputs/v10/metrics.json"); tp = json.loads(Path("results/v10_pages.json").read_text())["models"]["v10"]["page_threshold"]
    word = lambda s, t: "no verdict" if s is None else "ai" if s >= t else "none"; rows = []
    for f in sorted(ITEMS.iterdir()):
        img = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            rows.append({"file": f.name, "error": "unreadable", **{t: "no verdict" for t in TOOLS}}); continue
        v = live.analyze(img); r = {"file": f.name, "error": "", "path": v.path, "live_score": v.score, "live": word(v.score, v.threshold)}
        if v.path.startswith("line"):                    # single lines stay with V1 in both
            r |= {"v10_lines": None, "v10_score": v.score, "v10": r["live"]}
        else:
            ls = page_lines(grey(f), rescue=True); s = float(np.mean([v10.score_line(x).score for x in ls])) if len(ls) >= 4 else None
            r |= {"v10_lines": len(ls), "v10_score": s, "v10": word(s, tp)}
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT, index=False); print(len(rows), "images scored; V10 page threshold", tp); print({t: pd.DataFrame(rows)[t].value_counts().to_dict() for t in TOOLS}); print("verdicts sha256", hashlib.sha256(OUT.read_bytes()).hexdigest())


def join():
    from sklearn.metrics import roc_auc_score
    sha = hashlib.sha256(KEY.read_bytes()).hexdigest(); assert sha == KEY_SHA, "the key is not the published one"
    k = pd.read_csv(KEY, keep_default_na=False); v = pd.read_csv(OUT); d = k.merge(v, on="file", how="outer", validate="1:1", indicator=True); assert (d._merge == "both").all()
    out = {"key_sha256": sha, "verdicts_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(), "images": d.label.value_counts().to_dict(), "tools": {}, "by_tool": {}}
    for t in TOOLS:
        out["tools"][t] = {lab: g[t].value_counts().to_dict() for lab, g in d.groupby("label")}
        q = d[d[f"{t}_score"].notna()]; out["tools"][t]["auc_scored"] = round(float(roc_auc_score(q.label == "ai", q[f"{t}_score"])), 3)
        out["tools"][t]["highest_real"] = round(float(d[(d.label == "real")][f"{t}_score"].max()), 3)
        out["by_tool"][t] = {f"{a}: {b}": g[t].value_counts().to_dict() for (a, b), g in d.assign(tool=np.where(d.label == "real", d.source, d.tool)).groupby(["label", "tool"])}
    Path("results/blind_test2.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"score": score, "join": join}[sys.argv[1]]()
