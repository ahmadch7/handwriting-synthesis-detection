"""python tests/browser/softness_make.py OUT_DIR limit|test   pages and the softness Python measures on them (for softness_check.mjs)"""
import json, sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = ["src", "scripts"]
import v18_blur_trial as T  # noqa: E402
import v18_page_softness as P  # noqa: E402

OUT = Path(sys.argv[1])


def one(a):
    """For every person one scan or photo, blurred one way, in one form; what comes is different from person to person."""
    i, (w, path) = a; cv2.setNumThreads(1); g = cv2.imread(path, 0); k = 2000 / max(g.shape); g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else g; kind = ("scan", "phone")[i % 2]; how, px = P.LEVELS[i % len(P.LEVELS)]; form = P.FORMS[i // 2 % 3]
    x = T.form_of(P.blurred(P.look(g, kind, T.seed(w, "softness photo"))[0], how, px, 45), form, w, kind, how, str(px)); cv2.imwrite(str(OUT / f"{w}.png"), x); return f"{w}.png", P.page_softness(x)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); W = [(w, f"data/csafe/{w}_s01_pLND_r01.png") for w in T.people()["limit"]] if len(sys.argv) < 3 or sys.argv[2] == "limit" else [(w, f"data/csafe_new/{w}_s01_pWOZ_r02.png") for w in T.people()["test"]]
    with Pool(4) as p: want = dict(p.map(one, list(enumerate(W))))
    cv2.imwrite(str(OUT / "blank.png"), np.full((900, 700), 245, np.uint8)); want["blank.png"] = P.page_softness(np.full((900, 700), 245, np.uint8)); F = json.loads(P.FIT.read_text()); (OUT / "expected.json").write_text(json.dumps({"fit": {"coefficients": F["coefficients"], "line": F.get("line", .8)}, "pages": want})); print(len(want), "pages")
