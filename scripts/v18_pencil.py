"""Task AI (32): pencil. Real pencil pages of CREMMA-Wikipedia (CC BY 4.0; the writing tool is noted for every page) and what the line finder makes of them.   Rules: docs/v18_pencil_plan.md

python scripts/v18_pencil.py             judge -> results/v18_pencil.json      (steps(): where the writing of a pale page is lost)"""
import csv, json, multiprocessing, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
ROOT, DIR, OUT = Path("/home/user/htr-united/cremma-wikipedia"), Path("outputs/v18/pencil"), Path("results/v18_pencil.json")


def cremma():
    """Pages of the 21 adults who wrote at least one page in pencil: [{file, person, tool, extra}], and the people who build (7) and who judge (14), by lot."""
    import subprocess
    t = subprocess.run(["git", "-C", str(ROOT), "show", "HEAD:public_metadata.csv"], capture_output=True, text=True, check=True).stdout; r = list(csv.DictReader(t.splitlines())); teen = {x["writer_name"] for x in r if "teen" in x["extra_comment"]}; P = sorted({x["writer_name"] for x in r if x["writing_tool"].startswith("pencil")} - teen)
    at = {f.name: f for f in ROOT.glob("data/*/*.png")}; pages = [{"file": at[x["filename"]], "person": x["writer_name"], "pencil": x["writing_tool"].startswith("pencil"), "tool": x["writing_tool"], "extra": x["extra_comment"]} for x in r if x["writer_name"] in P and x["filename"] in at]
    lot = [P[i] for i in np.random.default_rng(32).permutation(len(P))]; return pages, {"build": sorted(lot[:7]), "judge": sorted(lot[7:])}


def pages_of(f):
    """{"with print": the crop as it is, "writing only": everything outside the marked lines painted as paper} and the number of marked lines."""
    t = f.with_suffix(".xml").read_text(encoding="utf-8"); g = cv2.imread(str(f), 0); mask = np.zeros_like(g); P = [np.array([int(float(v)) for v in q.split()]).reshape(-1, 2) for b in re.findall(r"<TextLine\b.*?</TextLine>", t, re.S) for q in re.findall(r'<Polygon POINTS="([^"]+)"', b)[:1]]
    for q in P: cv2.fillPoly(mask, [q.astype(np.int32)], 255)
    h = int(np.median([q[:, 1].max() - q[:, 1].min() for q in P])); n = max(5, h // 3) | 1; near = cv2.dilate(mask, np.ones((n, n), np.uint8)); y, x = np.where(near > 0); m = h // 2; c = (slice(max(0, y.min() - m), y.max() + m), slice(max(0, x.min() - m), x.max() + m)); paper = float(np.percentile(g[c], 75)); only = np.where(near > 0, g, np.uint8(paper))
    top = max(0, y.min() - 6 * h); return {"with print": g[top:c[0].stop, c[1]], "writing only": only[c]}, len(P)


def steps(g):
    """What is left of the writing after each step of binarize() and the line finder: share of the stroke pixels, number of lines."""
    from hwsd.preprocess import pipeline as L
    flat = L.flatten_illumination(cv2.medianBlur(g, 3)); stroke = flat < .85; stroke = stroke & (cv2.morphologyEx(stroke.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0); n = max(int(stroke.sum()), 1); cut = (flat < L.INK_THRESHOLD).astype(np.uint8); a = L.remove_rules(cut); b = L.drop_junk_components(a); c = L.drop_binding_holes(b)
    lab = cv2.connectedComponentsWithStats(a, connectivity=8)[2][1:, 4]; lines = [x for x in L._grey_lines(g, drop_slivers=True)[0]]
    return {"ink, share of paper brightness (10/50/90%)": np.percentile(flat[stroke], (10, 50, 90)).round(2).tolist() if stroke.any() else None, "left after the cut at 0.6": round(float((cut > 0)[stroke].sum() / n), 2), "after rules": round(float(a[stroke].sum() / n), 2), "after specks under 15 pixels": round(float(b[stroke].sum() / n), 2), "after binding holes": round(float(c[stroke].sum() / n), 2), "pieces, and their median size": [len(lab), int(np.median(lab)) if len(lab) else 0], "lines before the size rule": len(lines), "lines": sum(x.shape[1] >= 96 for x in lines)}


def pencil(g, strength, r):
    """Pencil made by program from a ball-pen scan: paler, with grain."""
    z = cv2.GaussianBlur(r.random(g.shape, np.float32), (0, 0), 1.); z = (z - z.min()) / np.ptp(z); return (255 - (255. - g) * strength * np.clip(.3 + 1.2 * z, 0, 1)).astype(np.uint8)


def start(): global D; import v18_judge as J; cv2.setNumThreads(1); J.start((str(J.V9_FILE.with_suffix(".json")), str(J.V9_FILE))); D = J.D[0]


def answer(g, pale):
    """Lines found, V9's score (None without 4 lines) and the sharpness the blur check sees."""
    from hwsd.detector.lines import normalize_text_height, page_sharpness
    from hwsd.preprocess.pipeline import page_lines
    L = page_lines(g, pale=pale)
    if len(L) < 4: return [len(L), None, None]
    return [len(L), float(np.mean([D.page_model()[0].score_line(x).score for x in L])), page_sharpness([normalize_text_height(x) for x in L])]


def same(g):
    from hwsd.preprocess.pipeline import page_lines
    a, b = page_lines(g), page_lines(g, pale=True); return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


def ink(g):
    from hwsd.preprocess import pipeline as L
    f = L.flatten_illumination(cv2.medianBlur(g, 3)); i = f[f < .93]; return float(np.percentile(i, 10)) if len(i) >= 500 else None


FORMS = ("as real", "paler", "lined", "dark grid", "photo", "photo, lined", "blur 0.7", "blur 1")


def program(w):
    import v18_blur_trial as T
    import v18_letters_make as M
    from hwsd.preprocess.pipeline import page_lines
    from v18_photo import photo
    f = DIR / "program" / f"{w}.json"
    if f.exists(): return json.loads(f.read_text())
    g = cv2.imread(f"data/csafe_new/{w}_s01_pWOZ_r02.png", 0); k = 2000 / max(g.shape); g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else g; r = lambda *a: np.random.default_rng(T.seed(w, "pencil", *a)); q = pencil(g, .75, r()); ruled = M.on_paper(q, "lined", seed=T.seed(w, "lined"))
    out = {"pen lines": len(page_lines(g)), "pen scan the same": same(g), "pen photo the same": same(photo(g, r("pen photo"))), "ink": [ink(g), ink(q)]}
    for n, x in zip(FORMS, (q, pencil(g, .5, r("pale")), ruled, M.on_paper(q, "dark grid", seed=T.seed(w, "grid")), photo(q, r("photo")), photo(ruled, r("photo lined")), T.blur(q, .7), T.blur(q, 1.))): out[n] = {"today": len(page_lines(x)), "pale": answer(x, True)}
    f.write_text(json.dumps(out)); return out


def real(p):
    d, n = pages_of(p["file"]); g = d["writing only"]; return {"pencil": p["pencil"], "person": p["person"], "marked": n, "ink": ink(g), "today": answer(g, False), "pale": answer(g, True), "the same": same(g), "with print, the same": same(d["with print"])}


def empty(i):
    import v18_letters_make as M
    from hwsd.preprocess.pipeline import page_lines
    from v18_photo import photo
    r = np.random.default_rng([3232, i]); e = np.clip(r.normal(r.uniform(225, 250), r.uniform(0, 4), (2000, 1500)), 0, 255).astype(np.uint8); k = ("plain", "lined", "grey grid", "dark grid", "dotted")[i % 5]; e = e if k == "plain" else M.on_paper(e, k, seed=5000 + i); e = photo(e, r) if i % 3 else e; return [bool(i % 3), k, len(page_lines(e)) >= 4, len(page_lines(e, pale=True)) >= 4]


def judge():
    import v18_blur_trial as T
    assert not OUT.exists(), "judged already"
    (DIR / "program").mkdir(parents=True, exist_ok=True); pages, who = cremma(); T0 = 0.6733651922293105
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn"), initializer=start) as ex: R = list(ex.map(real, [p for p in pages if p["person"] in who["judge"]])); E = list(ex.map(empty, range(300), chunksize=4)); Q = list(ex.map(program, T.people()["test"]))
    share = lambda v: [sum(v), len(v)]; res = {"real pencil": {"pages, people": [sum(x["pencil"] for x in R), len({x["person"] for x in R if x["pencil"]})], "ink level, pencil and pen (10/50/90%)": [np.percentile([x["ink"] for x in R if x["pencil"] == p and x["ink"]], (10, 50, 90)).round(2).tolist() for p in (True, False)]}}
    long = [x for x in R if x["pencil"] and x["marked"] >= 4]; res["real pencil"] |= {"4 marked lines or more: 4 lines found today": share([x["today"][0] >= 4 for x in long]), "with the repair": share([x["pale"][0] >= 4 for x in long]), "lines found of lines marked, all pencil pages, today": [sum(min(x["today"][0], x["marked"]) for x in R if x["pencil"]), sum(x["marked"] for x in R if x["pencil"])], "with the repair ": [sum(min(x["pale"][0], x["marked"]) for x in R if x["pencil"]), sum(x["marked"] for x in R if x["pencil"])], "flagged, highest score, with the repair": [sum(x["pale"][1] >= T0 for x in long if x["pale"][1] is not None), max([x["pale"][1] for x in long if x["pale"][1] is not None], default=None)], "each page: marked, today, repaired, ink": [[x["marked"], x["today"][0], x["pale"][0], round(x["ink"] or 9, 2)] for x in R if x["pencil"]]}
    A = [q for q in Q if q["pen lines"] >= 4]; res["program pencil, people whose pen page gives 4 lines"] = len(A); res["ink level of pen and program pencil, median"] = [round(float(np.median([q["ink"][i] for q in Q if q["ink"][i]])), 2) for i in (0, 1)]
    for n in FORMS:
        v = [q[n] for q in A]; s = [x["pale"] for x in v if x["pale"][1] is not None]; rep = [(q["pen lines"], q[n]) for q in A if q[n]["today"] < 4 and q[n]["pale"][0] >= 4]; res[n] = {"4 lines today": share([x["today"] >= 4 for x in v]), "4 lines with the repair": share([x["pale"][0] >= 4 for x in v]), "repaired pages with a wrong number of lines": share([abs(x["pale"][0] - p) > .2 * p for p, x in rep]), "flagged of answered": [sum(x[1] >= T0 for x in s), len(s)], "flagged, blur check on": sum(x[1] >= T0 and not (x[2] is not None and x[2] < .24) for x in s), "highest score": round(max(x[1] for x in s), 3) if s else None}
    res["pen pages changed: scans, photos, CREMMA pen, CREMMA pen with print"] = [share([not q["pen scan the same"] for q in Q]), share([not q["pen photo the same"] for q in Q]), share([not x["the same"] for x in R if not x["pencil"]]), share([not x["with print, the same"] for x in R if not x["pencil"]])]
    res["empty paper with 4 lines: today, repair, of"] = {k: [sum(e[2] for e in E if e[0] == ph), sum(e[3] for e in E if e[0] == ph), sum(e[0] == ph for e in E)] for k, ph in (("scans", False), ("photos", True))}; res["empty photos by paper: today, repair, of"] = {k: [sum(e[2] for e in E if e[0] and e[1] == k), sum(e[3] for e in E if e[0] and e[1] == k), sum(e[0] and e[1] == k for e in E)] for k in ("plain", "lined", "grey grid", "dark grid", "dotted")}
    ok = lambda a: a[0] >= .9 * a[1]; em = res["empty paper with 4 lines: today, repair, of"]; res["rules"] = {"1 real pencil": ok(res["real pencil"]["with the repair"]), **{f"1 {n}": ok(res[n]["4 lines with the repair"]) for n in ("as real", "paler", "lined", "photo", "photo, lined")}, "2": not any(a[0] for a in res["pen pages changed: scans, photos, CREMMA pen, CREMMA pen with print"]), "3": all(res[n]["flagged of answered"][0] <= .01 * res[n]["flagged of answered"][1] for n in ("as real", "paler", "lined")), "5": all(b - a <= .02 * c for a, b, c in em.values())}
    OUT.write_text(json.dumps(res, indent=1) + "\n"); print(json.dumps(res, indent=1))


if __name__ == "__main__": judge()
