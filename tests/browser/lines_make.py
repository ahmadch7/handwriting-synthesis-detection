"""python tests/browser/lines_make.py OUT_DIR WRITERS_JSON KEY N_PER_KIND [SEED]   pages of many kinds and the lines Python cuts from them (for lines_check.mjs)

PAGES=DIR in the environment: take the scans DIR/*.png instead of the CSAFE pages (WRITERS_JSON and KEY are then ignored, give "-" for both)."""
import base64, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
sys.path[:0] = ["src", "scripts"]
import v18_letters_make as M  # noqa: E402
from hwsd.preprocess.pipeline import find_paper, page_lines  # noqa: E402
from v18_degrade import degrade  # noqa: E402
from v18_holes_make import KINDS, with_holes  # noqa: E402
from v18_photo import photo  # noqa: E402

FORMS = ("scan", "degrade", "photo", "squared", "faint", "holes", "empty photo")
WAYS = {"v9": {}, "rescue": {"rescue": True}, "level": {"level": True}, "holes": {"real_holes": True}, "paper": {"paper": True}, "v18": {"rescue": True, "level": True, "real_holes": True, "paper": True}}


def work(j):
    cv2.setNumThreads(1); out, w, form, i, seed = j; r = np.random.default_rng([seed, i, FORMS.index(form)]); g = cv2.imread(w if w.endswith(".png") else f"data/csafe/{w}_s01_pLND_r01.png", 0)
    if form == "degrade": g = degrade(g, r)
    if form == "photo": g = photo(g, r)
    if form == "squared": g = M.on_paper(g, M.PAPERS[1 + i % 5], seed + i, 50)
    if form == "faint": g = np.clip(255 - (255. - g) * r.uniform(.3, .55) + r.normal(0, 3, g.shape), 0, 255).astype(np.uint8)
    if form == "holes": g = with_holes(g, KINDS[i % len(KINDS)], seed + i)[0]
    if form == "empty photo": g = photo(np.full(g.shape, 240, np.uint8), r)
    n = f"{form.replace(' ', '_')}_{i:03d}"; cv2.imwrite(f"{out}/{n}.png", g); L = {k: [[int(x.shape[1]), base64.b64encode(np.ascontiguousarray(x).tobytes()).decode()] for x in page_lines(g, **o)] for k, o in WAYS.items()}
    Path(f"{out}/{n}.json").write_text(json.dumps({"lines": L, "sheet": find_paper(g) is not None})); return n


if __name__ == "__main__":
    out, f, key, n = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]); seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0; out.mkdir(parents=True, exist_ok=True); own = os.environ.get("PAGES"); d = {key: sorted(map(str, Path(own).glob("*.png")))} if own else json.loads(Path(f).read_text()); ws = d[key] if key in d else d["split"][key]
    with ProcessPoolExecutor(4) as ex: names = list(ex.map(work, [(str(out), ws[(k * n + i) % len(ws)], form, i, seed) for k, form in enumerate(FORMS) for i in range(n)]))
    (out / "pages.json").write_text(json.dumps(names)); print(len(names), "pages")
