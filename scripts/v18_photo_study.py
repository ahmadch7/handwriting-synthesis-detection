"""Task I, the evaluation. Rules: docs/v18_photo_plan.md.   python scripts/v18_photo_study.py -> results/v18_photo.json      Human pages only."""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
import v18_photo as F, v18_source_test as T  # noqa: E402
from hwsd.preprocess.pipeline import find_paper  # noqa: E402
from v18_degrade import degrade  # noqa: E402
from hwsd.preprocess.pipeline import page_lines  # noqa: E402
from v18_degrade_study import numbers, tell  # noqa: E402

V18 = {"level": True, "rescue": True, "real_holes": True, "paper": True}


def cut(d, p):
    """Share of the true page that find_paper() would remove; None when it finds no sheet."""
    m = find_paper(d)
    if m is None: return None
    k = max(m.shape) / max(d.shape); true = cv2.fillConvexPoly(np.zeros(m.shape, np.uint8), np.int32(np.array(p["corners"]) * k), 1); return float(1 - (m & true).sum() / max(true.sum(), 1))


def work(j):
    cv2.setNumThreads(1); w, i = j
    if w is None:                                              # empty paper: whatever is found is desk, fold or thumb
        r = np.random.default_rng([i, 7]); g = np.clip(r.uniform(225, 252) + r.normal(0, 2, (3300, 2550)), 0, 255).astype(np.uint8); d, p = F.photo(g, np.random.default_rng([i, 9]), tell=True); return {"blank": len(page_lines(d, **V18)), "without": len(page_lines(d, **{**V18, "paper": False})), "how": p}
    g = cv2.imread(f"data/csafe/{w}_s01_pLND_r01.png", 0); s = 1024 / max(g.shape); small = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA); out = {"person": w, "clean lines": len(page_lines(g)), "clean v18": len(page_lines(g, real_holes=True)), "clean paper": len(page_lines(g, **V18)), "degrade": len(page_lines(degrade(g, np.random.default_rng([i, 3])), **V18))}
    for name, page, k in (("scan", g, 0), ("ai size", small, 1)): d, p = F.photo(page, np.random.default_rng([i, k]), tell=True); out[name, "before"], out[name, "after"], out[name, "lines"], out[name, "how"] = numbers(page), numbers(d), len(page_lines(d, **V18)), p; out[name, "cut"] = cut(d, p)
    return out


def main():
    ws = json.loads(Path("results/v18_blur_writers.json").read_text())["writers"]
    with ProcessPoolExecutor(4) as ex: Q = list(ex.map(work, [(w, i) for i, w in enumerate(ws)] + [(None, i) for i in range(200)], chunksize=4))
    R, B = [q for q in Q if "person" in q], [q for q in Q if "blank" in q]; acc = {v: {when: tell(R, when, s)[0] for when in ("before", "after")} for v, s in T.VIEWS.items()}
    L = [(r[k, "lines"], r["clean lines"], r[k, "how"]) for r in R for k in ("scan", "ai size")]; ok = float(np.mean([a >= 4 for a, _, _ in L])); close = float(np.mean([.7 * b <= a <= 1.3 * b for a, b, _ in L])); C = [(r[k, "cut"], r[k, "how"]["border"]) for r in R for k in ("scan", "ai size")]; empty = float(np.mean([b["blank"] >= 4 for b in B]))
    g = cv2.imread(f"data/csafe/{ws[0]}_s01_pLND_r01.png", 0); cv2.setNumThreads(1); ms = []
    for i in range(150): t = time.time(); F.photo(g, np.random.default_rng(i)); ms.append(1000 * (time.time() - t))
    by = lambda f: {str(k): round(float(np.mean([a >= 4 for a, _, h in L if f(h) == k])), 3) for k in sorted({f(h) for *_, h in L}, key=str)}
    rule = {"1 origin told apart before, at least 95%": acc["everything"]["before"] >= .95, "2 after it at most 60%": acc["everything"]["after"] <= .60, "3 at least 90% of the photos give 4 lines": ok >= .90, "4 empty paper gives 4 lines in at most 5% of photos": empty <= .05,
            "5 number of lines within 30% of the flat page on 80% of photos": close >= .80, "6 at most 150 ms on 95% of scans, one free core": float(np.percentile(ms, 95)) <= 150,
            "7 finding the paper removes more than 10% of a page in at most 2% of photos": float(np.mean([c is not None and c > .10 for c, _ in C])) <= .02}
    res = {"people": len(ws), "origin_told_apart": acc, "photos_with_4_lines": round(ok, 3), "by_desk": by(lambda h: h["desk"] if h["border"] else "no border"), "by_fold": by(lambda h: h["fold"]), "lines_within_30_percent": round(close, 3), "empty_paper_with_4_lines": round(empty, 3), "the_same_without_finding_the_paper": round(float(np.mean([b["without"] >= 4 for b in B])), 3), "sheet_found": {"border": round(float(np.mean([c is not None for c, b in C if b])), 3), "no border": round(float(np.mean([c is not None for c, b in C if not b])), 3)},
           "scans_whose_lines_change": sum(r["clean v18"] != r["clean paper"] and r["clean v18"] >= 4 for r in R), "after_degrade_4_lines": round(float(np.mean([r["degrade"] >= 4 for r in R])), 3),
           "empty_paper_desks": sorted({b["how"]["desk"] for b in B if b["blank"] >= 4}), "ms_50_95_max": [round(float(v)) for v in np.percentile(ms, [50, 95, 100])], "rule": rule}
    text = json.dumps(res, indent=1, default=lambda v: v.item()); Path("results/v18_photo.json").write_text(text + "\n"); print(text)


if __name__ == "__main__":
    main()
