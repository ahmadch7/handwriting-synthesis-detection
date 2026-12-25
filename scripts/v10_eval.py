"""Score V10 (and V9) and apply the pass rule. python scripts/v10_eval.py [judge]

PASS RULE, committed on Dec 24, 2026 before V10 was trained.
  Pages are read with the new line finder (page_lines with rescue=True) for both models. Threshold as for V8 and V9:
  highest calibration page score + 0.5 in log-odds; pages with fewer than 4 lines get no verdict. V9 gets a new threshold
  the same way, because the new line finder makes it judge pages it used to skip.
  V10 replaces V9 only if ALL hold
    (a) 0 real test pages flagged: V9's sets, the newly readable pages in them, the new web pages, and 80 pages of real
        tablet handwriting (40 clean, 40 as simulated photos; writers not in training)
    (b) more than half of the same 160 clean AI pages caught, and at least 130 of them (V9 caught 140: a small loss is
        allowed, a trade of old tools for new ones is not)
    (c) the same for their simulated phone photos (V9 134; at least 124)
    (d) it catches more Google image-model pages (Gemini, Nano Banana: never trained on) than V9
  GOAL, reported either way: more than half of those Google pages caught.
  Reported, not part of the rule: new pages from image models it knows (optimistic: other pages of the same collections
  were trained on), pen strokes from a generator it never saw, Emuru,
  DiffBrush, and the printed kit photographed twice (pages 17-20).
The blind internet sets are not touched here. A separate agent runs them after this rule is decided."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import v8_eval as e
import v9_eval as n
from v10_build import grey
from hwsd.preprocess import page_lines

LOG = Path("outputs/v10"); CSV = LOG / "scores.csv"; OUT = Path("results/v10_pages.json")
MODELS = {"v10": ("checkpoints/detector_v10.pt", "outputs/v10/metrics.json"), "v9": n.MODELS["v9"]}
CAL, OLD, NEW = n.CAL + ["cal_web"], n.OLD + n.NEW, ["web_test", "clean_tablet_real", "photo_tablet_real"]
GENS = {**n.GENS, "strokes_new": "data/m15_strokes/test/fake", "tablet_real": "data/m15_strokes/real_test/real"}
AI_SETS = ("ai_google", "ai_known_tools")


def extra(add, cvl, read):
    n.extra(add, cvl, read); L = json.loads((LOG / "lists.json").read_text()); it = lambda k: [(p, lambda p=p: grey(p)) for p in L[k]]
    add("cal_web", it("web_cal")); add("web_test", it("web_test")); add("ai_google", it("ai_test_new")); add("ai_known_tools", it("ai_test_seen"))
    man = pd.read_csv("data/v6_photo_b/manifest.csv", keep_default_na=False); rect = {(k["page"], k["row"]): k["rect"] for k in json.loads(Path("outputs/v6_kit/key.json").read_text())["lines"]}
    for lab in ("fake", "real"):
        def crop(m):
            pg = cv2.imread(f"data/v6_photo_b/pages/{m.phone}_{Path(m.photo).stem}.png", 0); x, y, w, h = rect[(m.page, m.row)]
            return pg[max(y - 30, 0):y + h + 30, max(x - 60, 0):x + w + 60]
        add(f"kitb_{lab}", [(f"{m.kind}-{m.page}-{m.row}", lambda m=m: crop(m)) for _, m in man[(man.split == "test") & (man.label == lab)].iterrows()])


def judge():
    need = {"cal_imgur2": 1200, "imgur_val": 700, "lab_records2": 200, "cal_web": 100, "web_test": 200, "clean_tablet_real": 40, "photo_tablet_real": 40, "ai_google": 20}
    e.judge(MODELS, CSV, "v10", CAL, OLD, NEW, need, report=("diffbrush", "emuru", "strokes_new"), rule=__doc__.split("PASS RULE, ")[1])      # writes OUT
    out = json.loads(OUT.read_text()); d = pd.read_csv(CSV, low_memory=False, dtype={"item": str})
    for k, r in out["models"].items():
        pg = d[d.line >= 0].groupby(["set", "item"])[k].agg(["mean", "size"]).reset_index(); r["ai_sets"] = {}
        for s in AI_SETS:
            q = pg[(pg.set == s) & (pg["size"] >= 4)]; r["ai_sets"][s] = {"pages": int(d[d.set == s].item.nunique()), "judged": len(q), "caught": int((q["mean"] >= r["page_threshold"]).sum())}
        if r["line_threshold"]:
            r["kit_second_photos"] = {lab: f"{int((d[(d.set == f'kitb_{lab}') & (d.line >= 0)].groupby('item')[k].mean() >= r['line_threshold']).sum())}/{int((d.set == f'kitb_{lab}').sum() and d[d.set == f'kitb_{lab}'].item.nunique())}" for lab in ("fake", "real")}
        judged = {s: r["real_pages"][s]["judged"] for s in ("cal_web", "web_test")}; assert judged["cal_web"] >= 60 and judged["web_test"] >= 120 and r["ai_sets"]["ai_google"]["judged"] >= 20, (judged, r["ai_sets"])
    a, b = out["models"]["v10"], out["models"]["v9"]; c = {m: int(a["page_rule"][m].split("/")[0]) for m in ("ai_clean", "ai_photo")}; g, h = a["ai_sets"]["ai_google"], b["ai_sets"]["ai_google"]
    out["v10_rule"] = {"a_real_flagged": sum(a["page_rule"]["real_flagged"].values()), "b_clean": c["ai_clean"], "c_photo": c["ai_photo"], "d_google_v10_v9_of": [g["caught"], h["caught"], g["pages"]],
                       "passes": sum(a["page_rule"]["real_flagged"].values()) == 0 and c["ai_clean"] >= 130 and c["ai_photo"] >= 124 and g["caught"] > h["caught"], "goal_half_of_google": g["caught"] > 0.5 * g["pages"]}
    out["result"] = f"V10 rule: {'PASS' if out['v10_rule']['passes'] else 'FAIL'}. Goal (half of the Google pages): {'yes' if out['v10_rule']['goal_half_of_google'] else 'no'}."
    OUT.write_text(json.dumps(out, indent=1)); print(json.dumps(out["v10_rule"], indent=1)); print({k: (r["ai_sets"], r.get("kit_second_photos"), r["ai_pages"]) for k, r in out["models"].items()}); print(out["result"])


if __name__ == "__main__":
    e.page_lines = lambda img: page_lines(img, rescue=True)
    e.ThreadPoolExecutor = lambda n: ThreadPoolExecutor(10)      # only speed: more pages cut at the same time
    if "judge" not in sys.argv:
        e.score(MODELS, CSV, extra, GENS)
    judge()
