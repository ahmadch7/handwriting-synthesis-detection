"""Study 2, the evaluation. Rules: docs/v18_letters_plan.md, committed before a calibration or evaluation page was measured.

python scripts/v18_letters_study.py cal  UJI_FILE FONT_DIR     40 calibration writers; may only LOWER the limit
python scripts/v18_letters_study.py eval UJI_FILE FONT_DIR     100 evaluation writers, once -> results/v18_letters.json"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v18_letters as L, v18_letters_make as M, v18_letters_truth as T  # noqa: E402

SEPARATE = ["architects-daughter", "gloria-hallelujah", "covered-by-your-grace", "rock-salt", "just-another-hand", "coming-soon", "schoolbell", "crafty-girls"]
JOINED = ["dancing-script", "sacramento", "cedarville-cursive", "la-belle-aurore"]
SHAPE = ("closest_quarter", "closest", "shape_var", "height_var", "width_var", "slant_var")
UJI = None


def make(kind, a, b):
    global UJI
    if kind == "human": return cv2.imread(f"data/csafe/{a}_{b}.png", 0)
    if kind in ("font", "joined font"): return M.font_page(f"{sys.argv[3]}/{a}.ttf", M.TEXTS[b % 2], tilt=.4 * (b > 1), seed=b)
    if kind == "pasted scan":
        r = T.csafe(a, want=True); g = cv2.imread(f"data/csafe/{a}_s01_pLND_r01.png", 0)
        if r is None: return None
        ang = L.estimate_skew_deg(L.binarize(L.even_ink(g))); h, w = g.shape
        if abs(ang) >= .3: g = cv2.warpAffine(g, cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1), (w, h), borderValue=255)
        return M.scan_pasted_page(g, r[1], r[2], M.TEXTS[1], seed=b)
    if UJI is None: UJI = M.uji(sys.argv[2])
    return M.pasted_page(UJI[a], M.TEXTS[b % 2], variants=1 + b % 2, jitter=(0, .05, .1)[b % 3], bent=(0, .02)[b // 3 % 2], seed=b)


def work(j):
    cv2.setNumThreads(1); g = make(*j[:3])
    if g is None: return j, None, 0
    g = M.capture(g, j[3], seed=sum(map(ord, str(j[1])))); t = time.time(); r = L.page_numbers(g); return j, r, time.time() - t


def main():
    part = sys.argv[1]; ws = json.loads(Path("results/v18_letters_writers.json").read_text())["split"][part]; out = Path(f"results/v18_letters{'_cal' if part == 'cal' else ''}.json")
    if part == "eval" and out.exists(): raise SystemExit("the evaluation has been run already")
    if part == "eval": L.LIMIT = json.loads(Path("results/v18_letters_cal.json").read_text())["limit"]
    tst = sorted(w for w in M.uji(sys.argv[2]) if w.startswith("tst")); J = []
    for c in M.CAPTURES:
        J += [("human", w, "s01_pLND_r01", c) for w in ws]
        if part == "eval": J += [("font", f, b, c) for f in SEPARATE for b in (0, 3)] + [("joined font", f, b, c) for f in JOINED for b in (0, 3)] + [("pasted", w, i, c) for i, w in enumerate(tst)] + [("pasted scan", w, i, c) for i, w in enumerate(ws[:30])]
    J += [("human", w, p, "as is") for w in ws for p in ("s02_pWOZ_r01", "s03_pPHR_r01")]
    with ProcessPoolExecutor(4) as ex: R = {j: (r, t) for j, r, t in ex.map(work, J, chunksize=8)}
    Path("outputs/v18").mkdir(parents=True, exist_ok=True); Path(f"outputs/v18/letters_{part}_raw.json").write_text(json.dumps([[*j, r] for j, (r, _) in R.items()]))      # stays on this machine
    human = {j: r for j, (r, _) in R.items() if j[0] == "human"}; low = sorted((r["closest_quarter"], j[1], j[2], j[3]) for j, r in human.items() if r)[:12]; print("lowest human pages", [(round(v, 3), *x) for v, *x in low])
    if part == "cal":
        limit = min(L.LIMIT, round(.8 * low[0][0], 3)); out.write_text(json.dumps({"writers": len(ws), "pages": len(human), "lowest_human": round(low[0][0], 4), "limit": limit}, indent=1) + "\n"); print("limit", limit); return
    flag = {j: L.looks_copied(r) for j, (r, _) in R.items()}; bad = sorted({j[1] for j in human if flag[j]})
    count = lambda k, c, p=None: [flag[j] for j in R if j[0] == k and j[3] == c and (p is None or j[2] == p)]
    show = lambda v: {"flagged": sum(x is True for x in v), "not_measured": sum(x is None for x in v), "pages": len(v)}
    fake = {k: {c: show(count(k, c)) for c in M.CAPTURES} for k in ("font", "joined font", "pasted", "pasted scan")}
    for c in M.CAPTURES:                                                                       # a page that could not be built is not a page
        n = sum(1 for j in R if j[0] == "pasted scan" and j[3] == c and R[j][1] == 0); fake["pasted scan"][c]["pages"] -= n; fake["pasted scan"][c]["not_measured"] -= n
    shift = {c: {n: round(float(np.median([human["human", w, "s01_pLND_r01", c][n] - human["human", w, "s01_pLND_r01", "as is"][n] for w in ws if all((human["human", w, "s01_pLND_r01", q] or {}).get(n) is not None for q in (c, "as is"))])), 3) for n in SHAPE} for c in M.CAPTURES[1:]}
    with ProcessPoolExecutor(4) as ex: tr = [r for r in ex.map(T.csafe, ws) if r]
    k, m = sum(r["same"] for r in tr), sum(r["pairs"] for r in tr); long = [human["human", w, p, "as is"] for w in ws for p in ("s01_pLND_r01", "s02_pWOZ_r01")]; sec = [t for r, t in R.values() if r]
    from scipy.stats import binomtest
    habits = {}
    for n in ("base_wander", "nearby_alike", "neighbour_effect", "size_drift", "slant_drift"):
        v = [np.mean(q) for w in ws if (q := [r[n] for p in ("s01_pLND_r01", "s02_pWOZ_r01") if (r := human["human", w, p, "as is"]) and r[n] is not None])]; up = sum(x > 0 for x in v)
        habits[n] = {"people": len(v), "above_zero": up, "median": round(float(np.median(v)), 3), "p_two_sided": float(f"{binomtest(up, len(v)).pvalue:.2g}")}
    stat = {n: [round(float(q), 3) for q in np.percentile([r[n] for r in long if r and r[n] is not None], [5, 50, 95])] for n in long[0] or {}}
    strong = [fake[k][c] for k in ("font", "pasted", "pasted scan") for c in M.CAPTURES]; meas = sum(r is not None for r in long)
    rule = {"1 no person flagged, any page, any capture": not bad, "2 at least 95% of font and pasted pages flagged, every kind and capture": all(v["flagged"] >= .95 * v["pages"] for v in strong),
            "3 at least 90% of long pages measured": meas >= .9 * len(long), "4 closest_quarter moves at most 0.05 (small images aside)": all(abs(v["closest_quarter"]) <= .05 for c, v in shift.items() if c != "small"),
            "5 at least 75% of matched pairs are the same letter": k >= .75 * m, "6 at most 3 seconds a page": max(sec) <= 3}
    res = {"limit": L.LIMIT, "people": len(ws), "people_flagged": len(bad), "human_pages": {f"{p} {c}": show([flag[j] for j in human if j[2] == p and j[3] == c]) for p, c in sorted({(j[2], j[3]) for j in human})},
           "lowest_human_values": [round(v[0], 3) for v in low], "artificial": fake, "highest_font_or_pasted_value": round(max(r["closest_quarter"] for j, (r, _) in R.items() if r and j[0] in ("font", "pasted", "pasted scan")), 3),
           "median_change_by_capture": shift, "matched_pairs_same_letter": f"{k}/{m}", "seconds_per_page": {"median": round(float(np.median(sec)), 2), "max": round(max(sec), 2)}, "human_habits": habits, "human_5_50_95": stat, "rule": {a: bool(b) for a, b in rule.items()}}
    text = json.dumps(res, indent=1, default=lambda v: v.item()); out.write_text(text + "\n"); print(text)


if __name__ == "__main__":
    main()
