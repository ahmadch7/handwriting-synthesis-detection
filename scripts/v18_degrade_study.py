"""Task G, the evaluation. Rules: docs/v18_degrade_plan.md.   python scripts/v18_degrade_study.py -> results/v18_degrade.json
Human pages only. Every person's page exists twice: as the 300 dpi scan and in the size of an AI picture. Can a simple model tell the two apart?"""
import json, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
import v18_degrade as D, v18_source_test as T  # noqa: E402
from hwsd.preprocess.pipeline import page_lines  # noqa: E402


def numbers(g):
    with tempfile.TemporaryDirectory() as d: f = f"{d}/p.png"; cv2.imwrite(f, g); return T.page_numbers(f)


def work(j):
    cv2.setNumThreads(1); w, i = j; g = cv2.imread(f"data/csafe/{w}_s01_pLND_r01.png", 0); s = 1024 / max(g.shape); small = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA); out = {"person": w}
    for name, page, k in (("scan", g, 0), ("ai size", small, 1)):
        t = time.time(); d = D.degrade(page, np.random.default_rng([i, k])); out[name, "ms"] = 1000 * (time.time() - t)
        out[name, "before"], out[name, "after"] = numbers(page), numbers(d)
        out[name, "lines plain"], out[name, "lines v18"] = len(page_lines(d)), len(page_lines(d, level=True, rescue=True, real_holes=True))
    return out


def tell(R, when, cols):
    """Balanced accuracy at naming the origin, on people the model has not seen; 0.5 = coin flip."""
    from sklearn.model_selection import GroupKFold
    ok = [(r["person"], k, r[k, when]) for r in R for k in ("scan", "ai size") if r[k, when] is not None]; X, y, g = np.array([x[2] for x in ok])[:, cols], np.array([x[1] for x in ok]), np.array([x[0] for x in ok]); p = np.empty(len(y), object)
    for a, b in GroupKFold(5).split(X, y, g): p[b] = T.model().fit(X[a], y[a]).predict(X[b])
    return round(float(np.mean([(p[y == k] == k).mean() for k in ("scan", "ai size")])), 3), len(y)


def main():
    ws = json.loads(Path("results/v18_blur_writers.json").read_text())["writers"]
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(work, list(zip(ws, range(len(ws)))), chunksize=4))
    acc = {v: {when: tell(R, when, s)[0] for when in ("before", "after")} for v, s in T.VIEWS.items()}; n = {when: tell(R, when, slice(0, 33))[1] for when in ("before", "after")}
    ms = [r[k, "ms"] for r in R for k in ("scan", "ai size")]; free = []; g = cv2.imread(f"data/csafe/{ws[0]}_s01_pLND_r01.png", 0); cv2.setNumThreads(1)
    for i in range(200): t = time.time(); D.degrade(g, np.random.default_rng(i)); free.append(1000 * (time.time() - t))
    enough = {q: round(float(np.mean([r[k, f"lines {q}"] >= 4 for r in R for k in ("scan", "ai size")])), 3) for q in ("plain", "v18")}
    rule = {"1 origin told apart before (at least 95%), so the test can see it": acc["everything"]["before"] >= .95, "2 after it at most 60% (coin flip 50%)": acc["everything"]["after"] <= .60, "3 at most 50 ms on 95% of scans, one free core": float(np.percentile(free, 95)) <= 50, "4 at least 95% of the pages still give 4 lines with the V18 line options": enough["v18"] >= .95}
    res = {"people": len(ws), "pages_measured": n, "origin_told_apart": acc, "pages_with_4_lines": enough, "ms_scan_50_95_max": [round(float(v), 1) for v in np.percentile(free, [50, 95, 100])], "rule": rule}
    text = json.dumps(res, indent=1, default=lambda v: v.item()); Path("results/v18_degrade.json").write_text(text + "\n"); print(text)


if __name__ == "__main__":
    main()
