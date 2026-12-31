"""Task M: which of the four line steps does V18 need? Rules: docs/v18_steps_plan.md.   python scripts/v18_steps_study.py -> results/v18_steps.json      Human pages only."""
import collections, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
import v18_letters_make as M  # noqa: E402
from hwsd.preprocess.pipeline import page_lines  # noqa: E402
from v18_degrade import degrade  # noqa: E402
from v18_photo import photo  # noqa: E402

STEPS = ("rescue", "level", "real_holes", "paper"); FORMS = ("scan", "degrade", "photo", "faint", "squared", "empty photo")
SETS = {"none (V9)": (), **{f"only {s}": (s,) for s in STEPS}, **{f"all but {s}": tuple(x for x in STEPS if x != s) for s in STEPS}, "all four": STEPS, "rescue + real_holes": ("rescue", "real_holes")}


def picture(w, form, i):
    r = np.random.default_rng([i, FORMS.index(form), 77]); g = cv2.imread(f"data/csafe/{w}_s01_pLND_r01.png", 0)
    if form == "degrade": return degrade(g, r)
    if form == "photo": return photo(g, r)
    if form == "faint": return np.clip(255 - (255. - g) * r.uniform(.3, .55) + r.normal(0, 3, g.shape), 0, 255).astype(np.uint8)
    if form == "squared": return M.on_paper(g, M.PAPERS[1 + i % 5], i, 50)
    if form == "empty photo": return photo(np.clip(r.uniform(225, 252) + r.normal(0, 2, g.shape), 0, 255).astype(np.uint8), r)
    return g


def work(j):
    cv2.setNumThreads(1); w, form, i = j; g = picture(w, form, i); out = {}
    for n, s in SETS.items(): L = page_lines(g, **{k: True for k in s}); out[n] = (len(L), sum(x.shape[1] / 64 for x in L))          # lines, and their length in line heights
    return form, w, out


def main():
    ws = json.loads(Path("results/v18_print_writers_3.json").read_text())["writers"]
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(work, [(w, f, i) for f in FORMS for i, w in enumerate(ws)], chunksize=3))
    ref = {w: o["only real_holes"] for f, w, o in R if f == "scan"}; T = collections.defaultdict(dict)
    for f in FORMS:
        v = [(w, o) for g, w, o in R if g == f]
        for n in SETS:
            c = np.array([o[n][0] for _, o in v]); T[n][f] = {"pages_with_4_lines": float((c >= 4).mean())}
            if f != "empty photo": T[n][f] |= {"right_number_of_lines": float(np.mean([.8 * ref[w][0] <= o[n][0] <= 1.2 * ref[w][0] for w, o in v])), "text_length_found": round(float(np.median([o[n][1] / ref[w][1] for w, o in v])), 3)}
    good = [f for f in FORMS if f != "empty photo"]; need = {}
    for s in STEPS:
        a, b = T["all four"], T[f"all but {s}"]; d = {f: {k: round(a[f][k] - b[f][k], 3) for k in a[f]} for f in FORMS}
        need[s] = {"what it adds to the other three": d, "needed": bool(any(d[f]["pages_with_4_lines"] >= .03 or d[f]["right_number_of_lines"] >= .05 or d[f]["text_length_found"] >= .03 for f in good) or d["empty photo"]["pages_with_4_lines"] <= -.03)}
    res = {"people": len(ws), "sets": T, "steps": need, "recommended": [s for s in STEPS if need[s]["needed"]]}; text = json.dumps(res, indent=1, default=lambda v: v.item()); Path("results/v18_steps.json").write_text(text + "\n"); print(text)


if __name__ == "__main__":
    main()
