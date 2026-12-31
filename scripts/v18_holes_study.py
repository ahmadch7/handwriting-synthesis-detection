"""Task F, the evaluation: a page cleanup that removes real holes and no letters. Rules: docs/v18_holes_plan.md.

python scripts/v18_holes_study.py                 the evaluation -> results/v18_holes.json
python scripts/v18_holes_study.py --folder DIR    other pages without holes: how much ink each version deletes (counts only)"""
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
from hwsd.preprocess import pipeline as q  # noqa: E402
from v18_holes_make import KINDS, with_holes  # noqa: E402

OUT = Path("results/v18_holes.json")


def raw(g):
    """binarize() before its last step"""
    g = cv2.medianBlur(g, 3); return q.drop_junk_components(q.remove_rules((q.flatten_illumination(g) < q.INK_THRESHOLD).astype(np.uint8)))


def work(j):
    cv2.setNumThreads(1); path, kind, i = j; g = cv2.imdecode(np.fromfile(path, np.uint8), 0)
    if g is None: return None
    m = np.zeros_like(g)
    if kind != "no holes": g, m = with_holes(g, kind, seed=i)
    ink = raw(g); t = time.time(); new = q.drop_real_holes(ink); t = time.time() - t; old = q.drop_binding_holes(ink); near = cv2.dilate(m, np.ones((9, 9))) > 0
    n, l, _, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8)); seen = [k for k in range(1, n) if ink[l == k].mean() > .3]; kept = lambda z: sum(z[l == k].mean() > .3 for k in seen); lost = lambda z: float(1 - z[~near].sum() / max(ink[~near].sum(), 1))
    lines = (len(q.page_lines(g)), len(q.page_lines(g, real_holes=True))) if kind == "no holes" else None
    return {"kind": kind, "holes": len(seen), "kept_new": kept(new), "kept_old": kept(old), "lost_new": lost(new), "lost_old": lost(old), "ms": 1000 * t, "lines": lines}


def show(v):
    p = lambda k: [round(float(x), 4) for x in np.percentile([r[k] for r in v], [50, 95, 100])]; o = {"pages": len(v), "ink_lost_new_50_95_max": p("lost_new"), "ink_lost_old_50_95_max": p("lost_old"), "ms_50_95_max": [round(x) for x in p("ms")]}
    if sum(r["holes"] for r in v): h = sum(r["holes"] for r in v); o |= {"holes": h, "holes_kept_new": sum(r["kept_new"] for r in v), "holes_kept_old": sum(r["kept_old"] for r in v), "pages_with_all_gone_new": sum(r["holes"] > 0 and r["kept_new"] == 0 for r in v), "pages_with_all_gone_old": sum(r["holes"] > 0 and r["kept_old"] == 0 for r in v)}
    if v[0]["lines"]: o |= {"lines_old": sum(r["lines"][0] for r in v), "lines_new": sum(r["lines"][1] for r in v), "pages_under_4_lines_old": sum(r["lines"][0] < 4 for r in v), "pages_under_4_lines_new": sum(r["lines"][1] < 4 for r in v)}
    return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--folder"); ap.add_argument("--workers", type=int, default=4); o = ap.parse_args()
    if o.folder: J = [(str(p), "no holes", 0) for p in sorted(Path(o.folder).rglob("*")) if p.suffix.lower() in (".png", ".jpg", ".jpeg") and not any(w in str(p).lower() for w in ("blind", "locked"))]
    else: ws = json.loads(Path("results/v18_letters_writers.json").read_text())["split"]["eval"]; J = [(f"data/csafe/{w}_{p}.png", "no holes", 0) for w in ws for p in ("s01_pLND_r01", "s02_pWOZ_r01")] + [(f"data/csafe/{w}_s01_pLND_r01.png", k, 500 + i) for k in KINDS for i, w in enumerate(ws)]
    with ProcessPoolExecutor(o.workers) as ex: R = [r for r in ex.map(work, J, chunksize=6) if r]
    res = {k: show([r for r in R if r["kind"] == k]) for k in dict.fromkeys(r["kind"] for r in R)}
    if o.folder: print(json.dumps(res, indent=1)); return
    spiral = [k for k in KINDS if "spiral" in k or k == "slots"]; ring = [k for k in KINDS if k not in spiral]; share = lambda ks: sum(res[k]["holes_kept_new"] for k in ks) / sum(res[k]["holes"] for k in ks); every = [r["lost_new"] for r in R]
    res["rule"] = {"1 full pages without holes: no page loses more than 0.5% of its ink": max(r["lost_new"] for r in R if r["kind"] == "no holes") <= .005, "2 pages with holes: at most 0.5% of the writing lost on 95% of pages": float(np.percentile(every, 95)) <= .005,
                   "3 at least 95% of spiral and slot holes removed": share(spiral) <= .05, "4 at least 70% of ring binder holes removed": share(ring) <= .30, "5 no more pages under 4 lines than with the old rule": res["no holes"]["pages_under_4_lines_new"] <= res["no holes"]["pages_under_4_lines_old"]}
    text = json.dumps(res, indent=1, default=lambda v: v.item()); OUT.write_text(text + "\n"); print(text)


if __name__ == "__main__":
    main()
