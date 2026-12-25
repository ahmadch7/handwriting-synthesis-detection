"""Score V11 (and V9, V10 for comparison) and apply the pass rule. python scripts/v11_eval.py   (needs both caches, see v11_cache.py)

PASS RULE, committed on Dec 24, 2026 before V11 was trained.
  Same line finder and same threshold recipe as V10: highest calibration page score + 0.5 in log-odds; pages with fewer than
  4 lines get no verdict. Two things change, both decided before V11 existed:
    1. "Not AI" now includes printed text. Printed pages and computer fonts join the calibration and the test.
    2. IMGUR5K contains pictures that are not handwriting (a desktop screenshot in a gothic font, metal letters, pen nibs).
       Three agents sorted all its calibration and test pictures by eye, without seeing any score. What is not handwriting
       is taken out of the calibration and of the test, and is reported on its own line.
  V11 goes online in place of V9 only if ALL hold
    (a) 0 real handwriting test pages flagged (all real sets of V10's rule, plus real pages in Arabic, Chinese, Russian and
        other scripts, which nobody tested before)
    (b) at most 1 in 200 pages without handwriting flagged: computer fonts, real printed pages, odd pages, and the test pictures
        taken out of IMGUR5K, counted together; none of these font designs or sources is in training
    (c) at least 130 of the same 160 clean AI pages and at least 124 of their 160 simulated phone photos
    (d) at least 20% of the image-model test pages from sources that V11 did not train on caught (the 38 Google pages of V10's
        test, new pages, and pages of tools never trained on if any were found), and more than V9 catches
    (e) third blind test, made by one agent and run by another after (a) to (d) are decided: no real page flagged, at most
        1 page without handwriting flagged, and more AI pages caught than V9
  Reported, not part of the rule: Ahmad's own ChatGPT and Gemini pages (same prompt as six training pages, so optimistic),
  V10's test pages from tools and collections it trained on (optimistic too), "text to handwriting" tools, pen strokes from an unseen generator, Emuru, DiffBrush, and the printed kit photographed twice
  (same iPhone, different light)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import v8_eval as e
import v10_eval as t

LOG = Path("outputs/v11")
MODELS = {"v11": "checkpoints/detector_v11.pt", "v10": "checkpoints/detector_v10.pt", "v9": "checkpoints/detector_v9.pt"}
CAL, OLD, NEW = t.CAL + ["cal_printed", "cal_fonts", "cal_scripts"], t.OLD, t.NEW + ["scripts_test"]
NO_HAND, AI_SETS = ("fonts_test", "fonts_windows", "printed_test", "not_handwriting_imgur_test", "not_handwriting_imgur_val"), ("ai_google", "ai_new", "ai_unseen", "ai_known_tools", "ai_own", "ai_script")
RULE_AI = ("ai_google", "ai_new", "ai_unseen")


def table(models=None):
    """All cached lines with one score column per model. Scores are kept per model, so a new model does not cost the old ones again."""
    parts = []
    for c in ("base", "tail1", "tail2", "new"):
        d = None
        for k, f in (models or MODELS).items():
            csv = LOG / f"s_{c}_{k}.csv"
            if not csv.exists() or csv.stat().st_mtime < max(Path(f).stat().st_mtime, (LOG / f"cache_{c}.csv").stat().st_mtime):
                from v11_score import score
                score(c, {k: f}).to_csv(csv, index=False)
            q = pd.read_csv(csv, low_memory=False, dtype={"item": str}); d = q if d is None else d.assign(**{k: q[k]})
        parts.append(d)
    d = pd.concat(parts, ignore_index=True); assert not d.duplicated(["set", "item", "line"]).any(), "a page was cached twice"
    drop = json.loads((LOG / "not_handwriting.json").read_text())                  # {set: {file: category}} from the three sorters
    for s, fs in drop.items():
        hit = (d.set == s) & d.item.isin(list(fs)); assert d[hit].item.nunique() == len(fs), f"{s}: a sorted picture is not in the cache"; d.loc[hit, "set"] = "not_handwriting_" + s
    kit = d.set.isin(["kit_fake", "kit_real"]); ks = list(models or MODELS)         # one row per printed kit line, as v8_eval.judge expects
    one = d[kit].groupby(["set", "item"]).agg({"line": "max", "w": "max", **{k: "mean" for k in ks}}).reset_index(); one["line"] = np.where(one[ks[0]].isna(), -1, 0)
    return pd.concat([d[~kit], one], ignore_index=True)


def main(name="v11"):
    """name: the model that is judged; it must be in MODELS."""
    OUT = Path(f"results/{name}_pages.json"); d = table(MODELS); csv = LOG / f"scores_{name}.csv"; d.to_csv(csv, index=False)
    old = pd.read_csv("outputs/v10/scores.csv", low_memory=False, dtype={"item": str}); m = d[d.line >= 0].merge(old[old.line >= 0], on=["set", "item", "line"], suffixes=("", "_then")); m = m[~m.set.str.startswith("kit")]      # the cache must give the old numbers again
    gap = (m.v10 - m.v10_then).abs(); print("cached scores against V10's own run:", len(m), "lines, largest gap", round(gap.max(), 4), ", 99.9% within", round(gap.quantile(0.999), 5)); assert len(m) > 60000 and gap.quantile(0.999) < 0.02
    need = {"cal_imgur": 1100, "cal_imgur2": 1000, "imgur_test": 600, "imgur_val": 550, "lab_records2": 200, "cal_web": 100, "web_test": 200, "clean_tablet_real": 40, "photo_tablet_real": 40, "ai_google": 20,
            "cal_printed": 100, "cal_fonts": 60, "cal_scripts": 40, "scripts_test": 40, "printed_test": 150, "fonts_test": 120, "fonts_windows": 60, "ai_new": 5}
    e.judge(MODELS, csv, name, CAL, OLD, NEW, need, report=("diffbrush", "emuru", "strokes_new"), rule=__doc__.split("PASS RULE, ")[1])      # writes OUT
    out = json.loads(OUT.read_text()); info = json.loads((LOG / "lists.json").read_text())["info"]
    pg = d[d.line >= 0].groupby(["set", "item"])[list(MODELS)].mean().join(d[d.line >= 0].groupby(["set", "item"]).size().rename("n")).reset_index()
    for k, r in out["models"].items():
        thr = r["page_threshold"]; big = pg[pg.n >= 4]; hit = big[big[k] >= thr]
        count = lambda s: {"pages": int(d[d.set == s].item.nunique()), "judged": int((big.set == s).sum()), "flagged": int((hit.set == s).sum()), "max": round(float(big[big.set == s][k].max()), 3) if (big.set == s).any() else None}
        r["no_handwriting"] = {s: count(s) for s in NO_HAND}; r["image_models"] = {s: count(s) for s in AI_SETS}
        r["imgur_not_handwriting"] = {s: count("not_handwriting_" + s) for s in ("cal_imgur", "cal_imgur2", "imgur_val", "imgur_test")}
        fam = big[big.set.isin(["ai_new", "ai_unseen", "ai_own", "ai_script"])]; fam = fam.assign(f=[info.get(i, {}).get("family", "?") for i in fam.item]); r["by_tool"] = {f: f"{int((q[k] >= thr).sum())}/{len(q)}" for f, q in fam.groupby("f")}
        if r["line_threshold"]:
            q = pg[pg.set.isin(["kitb_fake", "kitb_real"])]; r["kit_second_photos"] = {lab: f"{int((q[q.set == f'kitb_{lab}'][k] >= r['line_threshold']).sum())}/{d[d.set == f'kitb_{lab}'].item.nunique()}" for lab in ("fake", "real")}
    a, v9 = out["models"][name], out["models"]["v9"]; tot = lambda r, g, what: sum(x[what] for s, x in r[g].items() if g != "image_models" or s in RULE_AI)
    real = sum(a["page_rule"]["real_flagged"].values()); c = {m: int(a["page_rule"][m].split("/")[0]) for m in ("ai_clean", "ai_photo")}
    no, no_n, ai, ai9, ai_n = tot(a, "no_handwriting", "flagged"), tot(a, "no_handwriting", "judged"), tot(a, "image_models", "flagged"), tot(v9, "image_models", "flagged"), tot(a, "image_models", "pages")
    ok = {"a": real == 0, "b": no <= no_n / 200, "c": c["ai_clean"] >= 130 and c["ai_photo"] >= 124, "d": ai >= 0.2 * ai_n and ai > ai9}
    out[f"{name}_rule"] = {"a_real_flagged": real, "b_no_handwriting_flagged": f"{no}/{no_n}", "c_clean_photo": [c["ai_clean"], c["ai_photo"]], f"d_image_models_{name}_v9_of": [ai, ai9, ai_n], "holds": ok, "a_to_d": all(ok.values()), "e_blind_test_3": "not run yet"}
    out["result"] = f"{name.upper()} rule (a) to (d): {'PASS' if all(ok.values()) else 'FAIL'}"; OUT.write_text(json.dumps(out, indent=1))
    for k, r in out["models"].items():
        print(k, "threshold", round(r["page_threshold"], 3), "calibration max", round(r["calibration_page_max"], 3), "| no handwriting", {s: f"{x['flagged']}/{x['judged']}" for s, x in r["no_handwriting"].items()}, "| image models", {s: f"{x['flagged']}/{x['pages']}" for s, x in r["image_models"].items()}, r["by_tool"], "| clean/photo", r["page_rule"]["ai_clean"], r["page_rule"]["ai_photo"], "| real", r["page_rule"]["real_flagged"], r["page_rule"]["real_judged"])
    print(json.dumps(out[f"{name}_rule"], indent=1)); print(out["result"])


if __name__ == "__main__":
    sys.exit(main())
