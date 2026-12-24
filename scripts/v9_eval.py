"""Score V9 (and V8 for comparison) and apply V8's page rule unchanged.

python scripts/v9_eval.py

PASS RULE, committed on Dec 24, 2026 before V9 was trained. It is V8's page rule (see v8_eval.py), word for word:
  threshold = highest calibration page score + 0.5 in log-odds; pages with fewer than 4 lines get no verdict.
  V9 may judge full pages only if ALL hold
    (a) 0 real test pages flagged, old and new sets together
    (b) more than half of the same 160 clean AI pages caught
    (c) more than half of the same 160 pages caught after a simulated print and phone photo
  What changed is only the data: about 1,400 more calibration pages, and more real test pages, which makes (a) harder.

New real pages, never judged before: IMGUR5K validation split (about 800 web photos) and lab records from four other
experiments by the same 65 students. The old sets include the calligraphy photo V8 failed on, and V9's extra training
data was chosen because of it, so passing the old sets alone would be weak evidence.
Reported but not part of the rule: DiffBrush test pages (trained on that generator) and Emuru (never trained on)."""
from pathlib import Path

import v8_eval as e

LOG = Path("outputs/m13"); CSV = LOG / "scores.csv"
MODELS = {"v9": ("checkpoints/detector_v9.pt", "outputs/m13/metrics.json"), "v8": e.MODELS["v8"]}
CAL = e.CAL + ["cal_imgur2"]; NEW = ["imgur_val", "lab_records2"]; OLD = e.OLD + e.NEW
GENS = {"onedm": "data/m5_mix/test/fake", "fonts_unseen": "data/m5_fontB/test/fake", "constant": "data/m5_constant/test/fake", "vatr": "data/m6_vatr/test/fake",
        "diffbrush": "data/m13_diffbrush/test/fake", "emuru": "data/m14_emuru/test/fake", "iam_real": "data/m5_mix/test/real"}


def extra(add, cvl, read):
    cal2 = set((LOG / "imgur_calib2.txt").read_text().split("\n"))
    add("cal_imgur2", [x for x in e.folder("data/imgur5k/images_train") if x[0] in cal2])
    drop = set((LOG / "val_drop.txt").read_text().split("\n")); add("imgur_val", [x for x in e.folder("data/imgur5k/images_val") if x[0] not in drop]); add("lab_records2", e.folder("data/labrecords2/pages"))


if __name__ == "__main__":
    import sys
    if "judge" not in sys.argv:
        e.score(MODELS, CSV, extra, GENS)
    e.judge(MODELS, CSV, "v9", CAL, OLD, NEW, {"cal_imgur2": 1200, "imgur_val": 700, "lab_records2": 200}, report=("diffbrush", "emuru"), rule=__doc__.split("PASS RULE, ")[1])
