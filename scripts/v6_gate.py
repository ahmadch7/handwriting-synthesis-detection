"""Pass/fail for V6, with the rule fixed BEFORE any V6 result exists (Dec 22, 2026).

python scripts/v6_gate.py            (after `grey_eval.py v1 v6` has written outputs/grey/greyscores_v1_v6.csv)

Same procedure as the grey-mode experiment (results/grey_mode.json), so V6 is judged exactly
like V1, V3b, V4 and V5:
  threshold : chosen ONLY on GNHK train-split phone photos: the lowest score at which at most
              0.1% of their lines and none of their pages (page score = mean of its lines) are flagged.
  rule      : V6 (grey mode) replaces V1 only if ALL hold
    (a) 0 real pages flagged on GNHK test, CVL, IMGUR5K, friends and Ahmad's photos
    (b) <= 0.1% of those real lines flagged
    (c) > 50% of the printed-and-photographed AI lines on the held-out kit pages 17-20 caught
        (different writers; CONSTANT and font-B never trained on), over every phone
  also reported, not part of the rule: printed REAL lines flagged on pages 17-20, a phone that
  never photographed a training page (folder name starting with "heldout"), clean digital fakes.
Writes results/v6_photo.json.

V7 (added Dec 23, 2026, before V7 was trained): `v6_gate.py v7` applies the same rule to V7 with its
own scores (greyscores_v7.csv). V7 trains on half of the GNHK train pages, so its threshold comes
only from the other half (outputs/m11/calib_pages.txt). The real test sets have now been used to
judge many models, so a narrow pass would be weak evidence. Writes results/v7_photo.json.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from hwsd.detector.infer import Detector

REAL_SETS = ["gnhk_test", "cvl", "imgur5k", "friends", "ahmad_photos"]
MODELS = {"v1": ("checkpoints/detector_mix.pt", "outputs/m5/mix_metrics.json"),
          "v6": ("checkpoints/detector_v6.pt", "outputs/m10/metrics.json")}


def pick_threshold(cal, col):
    s = cal[col].to_numpy()
    page_max = cal.groupby("item")[col].mean().max()
    for t in np.unique(np.concatenate([s, [1.0]])):
        if (s >= t).mean() <= 0.001 and page_max < t:
            return float(t)
    # Scores can reach exactly 1.0; returning 1.0 here would still flag them with >=.
    raise SystemExit(f"{col}: no threshold protects the calibration photos; the model cannot be used")


NAME = sys.argv[1] if len(sys.argv) > 1 else "v6"
CSV, RESULT = "outputs/grey/greyscores_v1_v6.csv", "results/v6_photo.json"
if NAME == "v7":
    MODELS = {"v7": ("checkpoints/detector_v7.pt", "outputs/m11/metrics.json")}
    CSV, RESULT = "outputs/grey/greyscores_v7.csv", "results/v7_photo.json"


def main():
    df = pd.read_csv(CSV, low_memory=False).drop_duplicates(["set", "item", "line", "label"])
    if NAME == "v7":   # keep only calibration pages V7 never trained on
        ok = set(Path("outputs/m11/calib_pages.txt").read_text().split("\n"))
        df = df[(df.set != "calib_gnhk_train") | df.item.isin(ok)]
        assert df[df.set == "calib_gnhk_train"].item.nunique() == len(ok) == 258
    man = pd.read_csv("data/v6_photo/manifest.csv", keep_default_na=False)
    test = man[man.split == "test"].copy()
    dets = {k: Detector(*v) for k, v in MODELS.items()}
    for k, d in dets.items():
        test[k] = [d.score_line(cv2.imread(str(Path("data/v6_photo") / f), 0)).score for f in test.file]
    out = {"rule": __doc__.split("rule      :")[1].split("Writes")[0].strip().replace("V6 (grey", NAME.upper() + " (grey"), "models": {}}
    for k in MODELS:
        cal = df[df.set == "calib_gnhk_train"]
        thr = pick_threshold(cal, k)
        r = {"threshold": thr, "calib_lines": int(len(cal)), "calib_pages": int(cal.item.nunique())}
        pages_flagged = lines_flagged = n_pages = n_lines = 0
        for s in REAL_SETS:
            x = df[df.set == s]
            pf = int((x.groupby("item")[k].mean() >= thr).sum()); lf = int((x[k] >= thr).sum())
            r[s] = f"pages {pf}/{x.item.nunique()}, lines {lf}/{len(x)}"
            pages_flagged += pf; lines_flagged += lf; n_pages += x.item.nunique(); n_lines += len(x)
        r["REAL_total"] = f"pages {pages_flagged}/{n_pages}, lines {lines_flagged}/{n_lines} ({100 * lines_flagged / max(n_lines, 1):.3f}%)"
        for s in ["onedm", "fonts_unseen", "constant", "vatr"]:
            x = df[df.set == s]
            r[s] = f"caught {100 * (x[x.label == 1][k] >= thr).mean():.1f}%, real flagged {100 * (x[x.label == 0][k] >= thr).mean():.2f}%"
        fl = test[test.label == "fake"]; rl = test[test.label == "real"]
        r["kit_test"] = {kind: f"{int((g[k] >= thr).sum())}/{len(g)}" for kind, g in test.groupby("kind")}
        r["kit_test_by_phone"] = {ph: f"fakes {int((g[g.label == 'fake'][k] >= thr).sum())}/{int((g.label == 'fake').sum())}, "
                                      f"real {int((g[g.label == 'real'][k] >= thr).sum())}/{int((g.label == 'real').sum())}"
                                  for ph, g in test.groupby("phone")}
        y = (test.label == "fake").to_numpy()
        r["kit_test_auc"] = float(roc_auc_score(y, test[k])) if 0 < y.sum() < len(y) else None
        held = fl[fl.phone.str.startswith("heldout")]
        caught = float((fl[k] >= thr).mean()) if len(fl) else 0.0
        r["rule_check"] = {"a_no_real_pages": pages_flagged == 0,
                           "b_lines_le_0.1pct": lines_flagged <= 0.001 * n_lines,
                           "c_kit_fakes_gt_50pct": caught > 0.5,
                           "kit_fakes_caught": caught,
                           "kit_real_printed_flagged": float((rl[k] >= thr).mean()) if len(rl) else None,
                           "heldout_phone_fakes_caught": float((held[k] >= thr).mean()) if len(held) else None}
        r["passes"] = all(r["rule_check"][c] for c in ("a_no_real_pages", "b_lines_le_0.1pct", "c_kit_fakes_gt_50pct"))
        out["models"][k] = r
    out["result"] = (f"{NAME.upper()} passes: replace V1 in grey mode (review before shipping)." if out["models"][NAME]["passes"]
                     else f"{NAME.upper()} does not pass. V1 binary stays shipped.")
    Path("results").mkdir(exist_ok=True)
    Path(RESULT).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
