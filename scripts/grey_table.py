"""Recompute the grey-mode table for every model with ONE threshold function (v6_gate.pick_threshold).

python scripts/grey_table.py     -> results/grey_table.json
The first table (results/grey_mode.json) used thresholds on a 4-decimal grid, so V1 had 23 flagged real
lines there and 15 in results/v6_photo.json. Scores come from the caches written by grey_eval.py."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.argv = sys.argv[:1]
from v6_gate import REAL_SETS, pick_threshold  # noqa: E402

SRC = {"v1": "v1_v3b_v4", "v3b": "v1_v3b_v4", "v4": "v1_v3b_v4", "v5": "v5", "v6": "v1_v6", "v7": "v7"}
out = {}
for m, tag in SRC.items():
    f = Path(f"outputs/grey/greyscores_{tag}.csv")
    if not f.exists():
        continue
    d = pd.read_csv(f, low_memory=False).drop_duplicates(["set", "item", "line", "label"])
    cal = d[d.set == "calib_gnhk_train"]
    if m == "v7":
        cal = cal[cal.item.isin(Path("outputs/m11/calib_pages.txt").read_text().split("\n"))]
    try:
        t = pick_threshold(cal, m)
    except SystemExit as e:
        out[m] = {"unusable": str(e)}; print(m, out[m]); continue
    r = d[d.set.isin(REAL_SETS)]; p = r.groupby(["set", "item"])[m].mean(); s = d[d.set == "sim_print"]
    out[m] = {"threshold": t, "real_pages": f"{int((p >= t).sum())}/{len(p)}", "real_lines": f"{int((r[m] >= t).sum())}/{len(r)}",
              "sim_print_caught": round(float((s[s.label == 1][m] >= t).mean()), 3),
              **{k: round(float((d[(d.set == k) & (d.label == 1)][m] >= t).mean()), 3) for k in ("onedm", "fonts_unseen", "constant", "vatr")}}
    print(m, out[m])
Path("results/grey_table.json").write_text(json.dumps(out, indent=1))
