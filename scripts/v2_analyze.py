"""Threshold + short-line-rule experiments on outputs/v2/linescores.csv (no GPU).

Configs: model (v1 / v2), threshold source, min line width W (px at 64 px tall) below
which a line can't be flagged on its own (it still counts toward the page mean? no -
short lines are dropped from the page mean too, unless a page has nothing else).
Every threshold is chosen on VALIDATION data only (val_v2 = IAM val + GNHK val reals,
One-DM + font-A fakes). Test sets are only looked at to report.
"""
import json
import numpy as np
import pandas as pd

df = pd.read_csv("outputs/v2/linescores.csv", keep_default_na=False)
val = df[df.set == "val_v2"]
REAL_SETS = ["ahmad", "gnhk_test", "cvl", "imgur5k", "friends"]
FAKE_SETS = ["onedm_test", "fonts_unseen", "constant"]


def thr_zero_fp(model, W):
    r = val[(val.label == 0) & (val.width >= W)][model]
    return float(np.nextafter(r.max(), 1))  # strictest: no val real line flagged


configs = [("V1 (shipped)", "v1", 0.942900538444519, 0),
           ("V2 (1% FPR val)", "v2", 0.7977632284164429, 0)]
for W in (0, 384, 512):
    configs.append((f"V1 zero-FP-val W>={W}", "v1", thr_zero_fp("v1", W), W))
    configs.append((f"V2 zero-FP-val W>={W}", "v2", thr_zero_fp("v2", W), W))
configs += [(f"V1 W>={W}", "v1", 0.942900538444519, W) for W in (384, 512)]
configs += [(f"V2 W>={W}", "v2", 0.7977632284164429, W) for W in (384, 512)]

out = []
for name, m, t, W in configs:
    row = {"config": name, "model": m, "threshold": round(t, 4), "min_width": W}
    vv = val[val.label == 1]
    row["val_caught"] = round(float(((vv[m] >= t) & (vv.width >= W)).mean()), 4)
    for s in FAKE_SETS:
        d = df[df.set == s]
        f, r = d[d.label == 1], d[d.label == 0]
        row[f"{s}_caught"] = round(float(((f[m] >= t) & (f.width >= W)).mean()), 4)
        row[f"{s}_realFP"] = int(((r[m] >= t) & (r.width >= W)).sum())
    tot_l = tot_fp = tot_pages = tot_pfp = 0
    for s in REAL_SETS:
        d = df[df.set == s]
        fp = int(((d[m] >= t) & (d.width >= W)).sum())
        row[f"{s}_lineFP"] = f"{fp}/{len(d)}"
        tot_l += len(d); tot_fp += fp
        if s != "ahmad":
            def page_score(g):
                k = g[g.width >= W]
                return (k if len(k) else g)[m].mean()
            ps = d.groupby("item").apply(page_score)
            row[f"{s}_pageFP"] = f"{int((ps >= t).sum())}/{len(ps)}"
            tot_pages += len(ps); tot_pfp += int((ps >= t).sum())
    row["ALL_real_lineFP"] = f"{tot_fp}/{tot_l}"
    row["ALL_real_pageFP"] = f"{tot_pfp}/{tot_pages}"
    out.append(row)

res = pd.DataFrame(out)
res.to_csv("outputs/v2/experiments.csv", index=False)
cols = ["config", "threshold", "val_caught", "onedm_test_caught", "fonts_unseen_caught", "constant_caught",
        "ALL_real_lineFP", "imgur5k_lineFP", "gnhk_test_lineFP", "ALL_real_pageFP"]
print(res[cols].to_string(index=False))
# How long are the real lines each model flags? (short-line hypothesis)
for m, t in (("v1", 0.942900538444519), ("v2", 0.7977632284164429)):
    r = df[(df.label == 0) & (df.set.isin(REAL_SETS)) & (df[m] >= t)]
    print(m, "flagged real lines widths:", sorted(r.width.tolist()), "sets:", r.set.value_counts().to_dict())
f = df[df.label == 1]
print("fake width percentiles (1,5,10,50):", [int(np.percentile(f.width, q)) for q in (1, 5, 10, 50)])
rr = df[(df.label == 0) & df.set.isin(REAL_SETS)]
print("real-page line width percentiles (1,5,10,50):", [int(np.percentile(rr.width, q)) for q in (1, 5, 10, 50)])
