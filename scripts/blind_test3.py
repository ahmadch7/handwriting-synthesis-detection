"""Third blind internet test (docs/blind_test.md). One agent collected it and holds the key; a different agent runs `score`
without the key; `join` runs once, afterwards. New in this test: pages without handwriting (printed text, forms, charts).

Tools: live = the released package 0.5.2 as it is (V9 pages, V1 clean lines); v11 = the same, but pages are read with the new
line finder and scored by V11's ONNX file with the threshold from its own calibration (results/v11_pages.json)."""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ITEMS, OUT, KEY = Path("data/blind3/items"), Path("data/blind3/verdicts.csv"), Path("data/blind3_key/key.csv")
KEY_SHA = "TO BE PUBLISHED BEFORE V11 IS SCORED"
TOOLS = ("live", "v11")


def score():
    assert not OUT.exists(), "already scored: the verdicts are locked"
    from hwsd.detector.infer import Detector
    from hwsd.preprocess import page_lines
    from v10_build import grey
    tp = json.loads(Path("results/v11_pages.json").read_text())["models"]["v11"]["page_threshold"]; live, v11 = Detector(), Detector("outputs/onnx/detector_v11.onnx", threshold=tp)
    word = lambda s, t: "no verdict" if s is None else "ai" if s >= t else "none"; rows = []
    for f in sorted(p for p in ITEMS.iterdir() if p.is_file()):
        img = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            rows.append({"id": f.stem, "error": "unreadable", **{t: "no verdict" for t in TOOLS}}); continue
        v = live.analyze(img); r = {"id": f.stem, "error": "", "path": v.path, "live_score": v.score, "live": word(v.score, v.threshold)}
        if v.path.startswith("line"):                    # single lines stay with V1 in both
            r |= {"v11_lines": None, "v11_score": v.score, "v11": r["live"]}
        else:
            ls = page_lines(grey(f), rescue=True); s = float(np.mean([v11.score_line(x).score for x in ls])) if len(ls) >= 4 else None
            r |= {"v11_lines": len(ls), "v11_score": s, "v11": word(s, tp)}
        rows.append(r)
    d = pd.DataFrame(rows); d.to_csv(OUT, index=False); print(len(d), "images scored; V11 page threshold", tp); print({t: d[t].value_counts().to_dict() for t in TOOLS}); print("verdicts sha256", hashlib.sha256(OUT.read_bytes()).hexdigest())


def join():
    from sklearn.metrics import roc_auc_score
    sha = hashlib.sha256(KEY.read_bytes()).hexdigest(); assert sha == KEY_SHA, "the key is not the published one"
    k = pd.read_csv(KEY, keep_default_na=False, dtype=str); k["id"] = [Path(i).stem for i in k.id]; d = k.merge(pd.read_csv(OUT, dtype={"id": str}), on="id", how="outer", validate="1:1", indicator=True); assert (d._merge == "both").all()
    out = {"key_sha256": sha, "verdicts_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(), "images": d.label.value_counts().to_dict(), "tools": {}, "ai_by_tool": {}}
    for t in TOOLS:
        r = out["tools"][t] = {lab: g[t].value_counts().to_dict() for lab, g in d.groupby("label")}; q = d[d[f"{t}_score"].notna()]
        r["auc_ai_against_real"] = round(float(roc_auc_score((h := q[q.label != "not_handwriting"]).label == "ai", h[f"{t}_score"])), 3); r["highest_real"] = round(float(d[d.label == "real"][f"{t}_score"].max()), 3); r["highest_not_handwriting"] = round(float(d[d.label == "not_handwriting"][f"{t}_score"].max()), 3)
        out["ai_by_tool"][t] = {a: g[t].value_counts().to_dict() for a, g in d[d.label == "ai"].groupby("tool")}
    n = lambda t, lab: out["tools"][t].get(lab, {}).get("ai", 0); out["rule_e"] = {"real_flagged": n("v11", "real"), "not_handwriting_flagged": n("v11", "not_handwriting"), "ai_caught_v11_v9": [n("v11", "ai"), n("live", "ai")],
                                                                                   "holds": n("v11", "real") == 0 and n("v11", "not_handwriting") <= 1 and n("v11", "ai") > n("live", "ai")}
    Path("results/blind_test3.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"score": score, "join": join}[sys.argv[1]]()
