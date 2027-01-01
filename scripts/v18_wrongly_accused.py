"""Task AG (30c): which kinds of real writers come closest to being accused by V9?   Plan: docs/v18_wrongly_accused_plan.md

python scripts/v18_wrongly_accused.py strips OUT           one strip of each page, in a mixed order, for the raters
python scripts/v18_wrongly_accused.py score                V9's answers -> outputs/v18/accused/scores.json (not printed)
python scripts/v18_wrongly_accused.py check                the same with the blur check on
python scripts/v18_wrongly_accused.py count SURVEY.csv RATER1.json RATER2.json        -> results/v18_wrongly_accused.json (groups only, no person)"""
import csv, json, multiprocessing, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")]
DIR, OUT = Path("outputs/v18/accused"), Path("results/v18_wrongly_accused.json"); FORMS = ("scan", "pencil", "phone photo", "blurred by 0.7 pixel", "blurred by 1 pixel")
TWIN = "w0468"          # its page is the identical file as that of w0406: counted once (found by both raters)
people = lambda: sorted(f.name.split("_")[0] for f in Path("data/csafe").glob("*_s01_pLND_r01.png"))


def strips(out):
    """Sheets of 20 strips, numbered by lot. The key stays in DIR."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True); DIR.mkdir(parents=True, exist_ok=True); W = people(); order = [W[i] for i in np.random.default_rng(30).permutation(len(W))]; (DIR / "key.json").write_text(json.dumps({str(i + 1): w for i, w in enumerate(order)}))
    for s in range(0, len(order), 20):
        rows = []
        for i, w in enumerate(order[s:s + 20]):
            g = cv2.imread(f"data/csafe/{w}_s01_pLND_r01.png", 0); ink = (g < 150).sum(1); ys = np.flatnonzero(np.convolve(ink, np.ones(25) / 25, "same") > 8); a = int(ys[0]) if len(ys) else 0; x = np.flatnonzero((g < 150).any(0)); b = int(x[0]) if len(x) else 0; c = g[max(a - 10, 0):a + 420, max(b - 20, 0):b + 1700]; c = cv2.resize(c, (800, int(800 * c.shape[0] / c.shape[1])), interpolation=cv2.INTER_AREA); c = cv2.copyMakeBorder(c, 2, 2, 70, 0, cv2.BORDER_CONSTANT, value=255); cv2.putText(c, str(s + i + 1), (4, 40), cv2.FONT_HERSHEY_SIMPLEX, .9, 0, 2); c[-1] = 120; rows.append(c)
        h = max(len(rows) // 2 + len(rows) % 2, 1); cols = [np.vstack(rows[:h]), np.vstack(rows[h:])] if len(rows) > h else [np.vstack(rows)]; H = max(len(c) for c in cols); cv2.imwrite(str(out / f"sheet_{s // 20 + 1:02d}.png"), np.hstack([np.vstack([c, np.full((H - len(c), c.shape[1]), 255, np.uint8)]) for c in cols]))
    print(len(order), "strips")


def pages(w):
    """The five forms of one person's page."""
    from v18_blur_trial import blur, seed
    from v18_photo import photo
    g = cv2.imread(f"data/csafe/{w}_s01_pLND_r01.png", 0); r = np.random.default_rng(seed(w, "pencil")); z = cv2.GaussianBlur(r.random(g.shape, np.float32), (0, 0), 1.); z = (z - z.min()) / np.ptp(z)
    return {"scan": g, "pencil": (255 - (255. - g) * .55 * np.clip(.3 + 1.2 * z, 0, 1)).astype(np.uint8), "phone photo": photo(g, np.random.default_rng(seed(w, "accused"))), "blurred by 0.7 pixel": blur(g, .7), "blurred by 1 pixel": blur(g, 1.)}


def start(): global D; import v18_judge as J; cv2.setNumThreads(1); J.start((str(J.V9_FILE.with_suffix(".json")), str(J.V9_FILE))); D = J.D[0]


def one(w):
    f = DIR / "people" / f"{w}.json"
    if not f.exists(): f.write_text(json.dumps({k: (None if (v := D.analyze(g, kind="page")).path != "page" or v.score is None else float(v.score)) for k, g in pages(w).items()}))


def score():
    (DIR / "people").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn"), initializer=start) as ex: list(ex.map(one, people()))
    (DIR / "scores.json").write_text(json.dumps({w: json.loads((DIR / "people" / f"{w}.json").read_text()) for w in people()})); print("done")


def need():
    from scipy.stats import binom, fisher_exact
    n50, n33 = (int(np.ceil(np.log(.05) / np.log(1 - p))) for p in (.02, .03)); r = np.random.default_rng(0)
    for n in range(50, 800, 25):
        a, b = r.binomial(n, .05, 600), r.binomial(475, .01, 600)
        if np.mean([fisher_exact([[x, n - x], [y, 475 - y]])[1] < .05 for x, y in zip(a, b)]) >= .8: break
    return {"0 flagged shows at most 1 in 50 (95% sure)": n50, "0 flagged shows at most 1 in 33": n33, "to notice 5% against 1% in the others, 8 of 10 tries": n}


def count(survey, *raters):
    from scipy.stats import beta, fisher_exact
    S = json.loads((DIR / "scores.json").read_text()); key = json.loads((DIR / "key.json").read_text()); R = [{key[str(k)]: v for k, v in json.loads(Path(f).read_text()).items()} for f in raters]; V = {f"w{int(r['wid']):04d}": r for r in csv.DictReader(open(survey, encoding="utf-8-sig"))}; W = [w for w in people() if w != TWIN]; lim = .6733651922293105
    usa = next(k for k in next(iter(V.values())) if "usa" in k.lower() and "region" not in k.lower()); both = lambda t: {w for w in W if all(t in r[w] for r in R)}
    K = {"all": set(W), "aged 18 to 24": {w for w in W if V.get(w, {}).get("agegroup", "").startswith("18")}, "left-handed": {w for w in W if V.get(w, {}).get("hand") == "left"}, "third grade outside the USA": {w for w in W if V.get(w, {}).get(usa, "").upper() == "FALSE"}} | {n: both(t) for n, t in (("prints in capitals", "capitals"), ("very neat", "neat"), ("hard to read or very irregular", "irregular"), ("joined writing", "joined"), ("separate letters", "separate"))}
    rng = lambda k, n: [round(float(beta.ppf(.025, k, n - k + 1)) if k else 0., 3), round(float(beta.ppf(.975, k + 1, n - k)) if k < n else 1., 3)]; res = {"people": len(W), "raters agree (share of people, both say or both do not say)": {t: round(float(np.mean([len({t in r[w] for r in R}) == 1 for w in W])), 3) for t in ("capitals", "neat", "irregular", "joined", "separate")}, "kinds": {}, "needed": need()}
    for name, P in K.items():
        q = {"people": len(P)}
        for f in FORMS:
            a = {w: S[w][f] for w in W if S[w][f] is not None}; me = [w for w in P if w in a]; n = len(me)
            if not n: continue
            k = sum(a[w] >= lim for w in me); top = set(sorted(a, key=a.get, reverse=True)[:int(round(.05 * len(a)))]); t = sum(w in top for w in me); o = len(a) - n; p = 1. if not o else float(fisher_exact([[t, n - t], [len(top) - t, o - (len(top) - t)]])[1]); q[f] = {"with an answer": n, "flagged": k, "range_95": rng(k, n), "among the 5% with the highest score": t, "expected": round(.05 * n, 1), "range of that share": rng(t, n), "chance by luck": round(p, 4), "reading": "too few to say" if n < 30 else "" if not o else "STANDS OUT" if p < .005 else "a hint" if p < .05 else "no sign here"}
        res["kinds"][name] = q
    OUT.write_text(json.dumps(res, indent=1) + "\n"); return res


def soft_one(w):
    """How sharp the same pages are: as the old blur check sees them (lines), and the new number (whole page)."""
    from hwsd.detector.lines import normalize_text_height, page_sharpness
    from hwsd.preprocess.pipeline import page_lines
    from v18_page_softness import page_softness
    f = DIR / "sharp" / f"{w}.json"
    if f.exists(): return json.loads(f.read_text())
    cv2.setNumThreads(1); out = {}
    for k, g in pages(w).items():
        if k == "pencil": continue
        L = [normalize_text_height(l) for l in page_lines(g)]; s = page_sharpness(L) if len(L) >= 4 else None; out[k] = [None if s is None else float(s), page_softness(g)]
    f.write_text(json.dumps(out)); return out


def check():
    """The wrong flags that are left with the blur check on (limits 0.24 and 0.27), and the answers it costs on sharp pages."""
    (DIR / "sharp").mkdir(exist_ok=True); W = [w for w in people() if w != TWIN]; S = json.loads((DIR / "scores.json").read_text())
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as ex: Q = dict(zip(W, ex.map(soft_one, W, chunksize=4)))
    T = 0.6733651922293105; res = {}
    for k in Q[W[0]]:
        A = [w for w in W if S[w][k] is not None]; F = [w for w in A if S[w][k] >= T]; row = {"answered": len(A), "flagged": len(F)}
        for name, soft in (("0.24", lambda q: q[0] < .24), ("0.27", lambda q: q[0] < .27), ("new number, 0.89", lambda q: q[1] is not None and q[1] > .89), ("new number, 0.60", lambda q: q[1] is not None and q[1] > .60)): row[name] = {"wrong flags left": sum(not soft(Q[w][k]) for w in F), "pages it calls too blurred, of all answered": sum(soft(Q[w][k]) for w in A)}
        res[k] = row; print(k, row)
    f = Path("results/v18_wrongly_accused.json"); f.write_text(json.dumps(json.loads(f.read_text()) | {"with the blur check on": res}, indent=1) + "\n")


if __name__ == "__main__":
    r = {"strips": strips, "score": score, "count": count, "check": check}[sys.argv[1]](*sys.argv[2:])
    if sys.argv[1] == "count":
        print(r["raters agree (share of people, both say or both do not say)"], r["needed"])
        for k, v in r["kinds"].items(): print(k, v["people"]); [print("   ", f, v[f]) for f in FORMS if f in v]
