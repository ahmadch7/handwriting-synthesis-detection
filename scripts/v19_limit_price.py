"""Task 55 in 57: what the strict limit costs, how many people a less strict one needs, how often a good version fails by luck. Plan: docs/v19_limit_price_plan.md. Changes no rule.

python scripts/v19_limit_price.py table SCORES.json [--out FILE.json]      the price of every part of the limit
python scripts/v19_limit_price.py people                                   people needed for "at most 1 in N"; how far the highest of n moves by luck
python scripts/v19_limit_price.py chance                                   points a and g failed by luck, from the real tails of V7 to V12 (results/v8_pages.json to v12_pages.json)
python scripts/v19_limit_price.py record                                   what a higher limit cost V9 and V10 on the older AI pages, from the same files
python scripts/v19_limit_price.py illustrate UJIPENCHARS2.txt FONT_DIR SCORES.json [--saved OLD.json]     V9 on CSAFE and on pages made here -> SCORES.json (stays on this machine)

SCORES.json: {"scale": "log-odds" or "probability",
              "real": [[person or null, kind, score or null], ...]      one entry a calibration page; kind: "handwriting", "computer font", "print" ...
              "ai":   [[tool, score or null], ...]}                     one entry an AI page; null = fewer than 4 lines: missed
A person of null is counted as a person of their own, which makes the people numbers too kind; the table then says so. Prints no person."""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; MARGIN = .5
logit = lambda p: float(np.log(max(p, 1e-9) / max(1 - p, 1e-9)))


def load(f):
    """(real: persons, kinds, scores of the answered pages; {tool: scores, missed = -inf}; pages without a person), scores in log-odds."""
    d = json.loads(Path(f).read_text()); s = d.get("scale")
    if s not in ("log-odds", "probability"): raise SystemExit('stopped: "scale" must be "log-odds" or "probability"')
    def lo(x):
        if s == "log-odds": return float(x)
        if not 0 <= x <= 1: raise SystemExit("stopped: a probability outside 0 to 1")
        return logit(x)
    real = [(f"?{i}" if p is None else str(p), k, lo(x)) for i, (p, k, x) in enumerate(d["real"]) if x is not None]; ai = defaultdict(list)
    for t, x in d["ai"]: ai[t].append(-np.inf if x is None else lo(x))
    if not real or not ai: raise SystemExit("stopped: no answered real page or no AI page")
    return (np.array([r[0] for r in real]), np.array([r[1] for r in real]), np.array([r[2] for r in real])), {t: np.array(v) for t, v in ai.items()}, sum(r[0] is None for r in d["real"] if r[2] is not None)


def tops(who, x):
    """Every person's highest page."""
    u, i = np.unique(who, return_inverse=True); m = np.full(len(u), -np.inf); np.maximum.at(m, i, x); return u, m


def highest(v, k): return float(np.sort(v)[::-1][k]) if k < len(v) else float("nan")


def rules(kinds):
    """{name: limit from (who, kind, score)}"""
    R = {"today: highest page + 0.5": lambda w, k, x: x.max() + MARGIN, "highest page + 0.25": lambda w, k, x: x.max() + .25, "highest page + 0": lambda w, k, x: float(x.max())}
    R |= {f"{n} highest page{'s' * (n > 1)} out, + 0.5": lambda w, k, x, n=n: highest(x, n) + MARGIN for n in (1, 2, 3, 5, 10)} | {f"{n} highest {'people' if n > 1 else 'person'} out, + 0.5": lambda w, k, x, n=n: highest(tops(w, x)[1], n) + MARGIN for n in (1, 2, 5, 10)}
    R |= {f"1 in {n:,} people over it, + 0": lambda w, k, x, n=n: (lambda m: float(np.nextafter(highest(m, int(len(m) / n + 1e-9)), np.inf)))(tops(w, x)[1]) for n in (1000, 200, 100)}
    return R | ({f"without {q}, + 0.5": lambda w, k, x, q=q: x[k != q].max() + MARGIN if (k != q).any() else float("nan") for q in sorted(kinds)} if len(kinds) > 1 else {})


def new_people(rule, who, kind, x, times=400, seed=19):
    """Share of people over a limit that was made from the other half of the people."""
    r = np.random.default_rng(seed); u, m = tops(who, x); i = np.searchsorted(u, who); got = []
    for _ in range(times): h = r.permutation(len(u)) < len(u) // 2; a = h[i]; t = rule(who[a], kind[a], x[a]) if a.any() else np.nan; got += [] if np.isnan(t) else [float((m[~h] >= t).mean())]
    return float(np.mean(got)) if got else float("nan")


def tail(m):
    """Step s of the upper tail: mean distance of the top 5% of people (at least 10) above the next one."""
    k = min(max(10, int(.05 * len(m))), len(m) - 1); v = np.sort(m)[::-1]; return float((v[:k] - v[k]).mean())


def table(f):
    (who, kind, x), ai, unknown = load(f); u, m = tops(who, x); o = np.argsort(-x); s = tail(m); rows, base = {}, None
    for name, rule in rules(set(kind)).items():
        t = float(rule(who, kind, x))
        if np.isnan(t): continue          # fewer pages than are to be left out
        c = {k: float((v >= t).mean()) for k, v in ai.items()}; c["mean of the tools"] = float(np.mean(list(c.values()))); base = base or c; d = round(100 * (c["mean of the tools"] - base["mean of the tools"]), 1)
        rows[name] = {"limit": round(t, 3), "calibration people over it": int((m >= t).sum()), "of 100 new people over it": round(100 * new_people(rule, who, kind, x), 2), "caught": {k: round(v, 3) for k, v in c.items()}, "points more than today": d, "reading": "" if name.startswith("today") else "expensive" if d >= 10 else "noticeable" if d >= 5 else "cheap"}
    return {"real pages with an answer": len(x), "people": len(u), "pages whose person is not known": unknown, "pages by kind": {str(k): int((kind == k).sum()) for k in sorted(set(kind))}, "AI pages by tool": {k: len(v) for k, v in ai.items()},
            "the ten highest pages": [[round(float(x[i]), 2), str(kind[i])] for i in o[:10]], "people behind the ten highest pages": len(set(who[o[:10]])), "step of the upper tail": round(s, 3), "0.5 more divides the new people over the limit by about": round(float(np.exp(MARGIN / s)), 1), "limits": rows}


# ---- people
def needed(rate, k):
    """Smallest number of people so that k flagged shows a true rate of at most this, 95% sure."""
    from scipy.stats import binom
    lo, hi = k + 1, int(20 * (k + 3) / rate)
    while lo < hi: n = (lo + hi) // 2; lo, hi = (lo, n) if binom.cdf(k, n, rate) <= .05 else (n + 1, hi)
    return lo


def luck(n, s=1.):
    """The highest of n people, upper tail exponential with step s: 5%, middle, 95% of its place, in log-odds above the place that 1 person in n passes."""
    return [float(s * -np.log(n * (1 - q ** (1 / n)))) for q in (.05, .5, .95)]


def people(s=None):
    res = {"people needed, 95% sure": {f"at most 1 in {n:,}": {f"{k} flagged": needed(1 / n, k) for k in (0, 1, 2)} for n in (100, 200, 1000)},
           "limit = highest of n people, + 0": {str(n): {"new people over it, on average 1 in": n + 1, "could be 1 in (95% sure)": round(1 / (1 - .05 ** (1 / n)))} for n in (100, 300, 1000, 3000)},
           "where the highest of n people lies by luck, in steps of the tail (5%, middle, 95%)": {str(n): [round(v, 2) for v in luck(n)] for n in (100, 300, 1000, 3000)}, "twice as many people move the highest up by, in steps of the tail": round(float(np.log(2)), 2)}
    if s: res["with the step of this table"] = {"step": round(s, 3), "the highest moves by luck over (5 to 95%), log-odds": round(luck(1000, s)[2] - luck(1000, s)[0], 2), "0.5 is as good as so many times the people": round(float(np.exp(MARGIN / s)), 1)}
    return res


# ---- a good version and luck
FILES = {"v7": "v8", "v8": "v8", "v9": "v9", "v10": "v10", "v11": "v11", "v12": "v12"}          # version: the file that first judged it
SAME = {"cal_gnhk": "gnhk", "gnhk_test": "gnhk", "cal_imgur": "imgur", "cal_imgur2": "imgur", "imgur_test": "imgur", "imgur_val": "imgur", "cal_cvl": "cvl", "cvl_test": "cvl", "cal_web": "web", "web_test": "web", "lab_records": "lab", "lab_records2": "lab", "cal_scripts": "scripts", "scripts_test": "scripts"}
CAL_SETS, OLD_SETS, NEW_SETS, SIZES = 3850, 3715, {"new 1": 521, "new 2": 287, "new 3": 37}, (3850, 3715, 845)


def sets(version):
    """[(set, pages with an answer, highest page in log-odds)] of the real pages of one version."""
    d = json.loads((ROOT / f"results/{FILES[version]}_pages.json").read_text())["models"][version]; return [(k, v["judged"], logit(v["max"])) for k, v in d["real_pages"].items() if v["judged"] and v["max"] is not None]


def fitted(S):
    """(step s, mean m, spread t of the collections) from the highest pages: max_j = m_c + s (ln n_j + Gumbel)."""
    g = defaultdict(list); [g[SAME.get(k, k)].append((np.log(n), x)) for k, n, x in S]; pairs = [v for v in g.values() if len(v) > 1]; dof = sum(len(v) - 1 for v in pairs); s = .3
    for _ in range(200): s = .5 * s + .5 * np.sqrt(6 / np.pi ** 2 * sum(((z := np.array([x - s * l for l, x in v])) - z.mean()) @ (z - z.mean()) for v in pairs) / dof)          # the step stands on both sides
    m = np.array([np.mean([x - s * l for l, x in v]) for v in g.values()]) - .5772 * s; noise = np.mean([np.pi ** 2 / 6 * s ** 2 / len(v) for v in g.values()]); return float(s), float(m.mean()), float(np.sqrt(max(m.var(ddof=1) - noise, 0)))


def by_luck(s, m, t, cal, old, new, tries=20000, seed=57):
    """Share of tries in which a fails (an old page over the limit), g fails (two new ones), either. cal, old, new: {set: pages}; sets of one collection share its place."""
    r = np.random.default_rng(seed); place = {c: m + t * r.normal(size=tries) for c in {SAME.get(k, k) for k in (*cal, *old, *new)}}; at = lambda k: place[SAME.get(k, k)]
    lim = np.max([at(k) + s * (np.log(n) + r.gumbel(size=tries)) for k, n in cal.items()], 0) + MARGIN; count = lambda X: r.poisson(sum(n * np.exp(np.clip(-(lim - at(k)) / s, None, 20)) for k, n in X.items())); a, g = count(old) > 0, count(new) > 1; return [float(v.mean()) for v in (a, g, a | g)]


def one_population(s, cal=3850, old=3715, new=845): q = np.exp(-MARGIN / s); A, B = q * (old + new) / cal, q * new / cal; return float(1 - (1 / (1 + A) + B / (1 + A) ** 2))


def chance():
    from scipy.stats import binom
    res, pred, seen = {}, [], []; big = {k: n for k, n, _ in sets("v12")}; fix = lambda X, total: {k: n * total / sum(X.values()) for k, n in X.items()}
    for v in FILES:
        S = sets(v); cal = [q for q in S if q[0].startswith("cal_")]; old = [q for q in S if q not in cal]; gap = max(q[2] for q in old) - max(q[2] for q in cal); s, m, t = fitted(S); own = by_luck(s, m, t, {k: n for k, n, _ in cal}, {k: n for k, n, _ in old}, {"none": 1e-9})[0]; pred.append(own); seen.append(gap > MARGIN)
        q = by_luck(s, m, t, fix({k: n for k, n in big.items() if k.startswith("cal_")}, SIZES[0]), fix({k: n for k, n in big.items() if not k.startswith("cal_")}, SIZES[1]), NEW_SETS)
        res[v] = {"calibration pages": sum(q_[1] for q_ in cal), "test pages": sum(q_[1] for q_ in old), "highest test page above highest calibration page": round(gap, 2), "point a fails": bool(gap > MARGIN), "step s": round(s, 2), "spread of the collections t": round(t, 2), "model: a fails at its own sizes": round(own, 2), "model, V18's sizes: a fails": round(q[0], 2), "g fails": round(q[1], 2), "a or g fails": round(q[2], 2), "the same if all pages were one population": round(one_population(s), 2)}
    p = float(np.mean(pred)); n = len(seen); lo, hi = int(binom.ppf(.05, n, p)), int(binom.ppf(.95, n, p)); k = sum(seen)
    return {"versions": res, "point a failed, by the record": f"{k} of {n}", "the model expects": round(p * n, 1), "its 90% range": [lo, hi], "model and record": "agree" if lo <= k <= hi else "CONTRADICT EACH OTHER: do not use", "V18's sizes, mean of the versions: a or g fails by luck": round(float(np.mean([q["a or g fails"] for q in res.values()])), 2), "lowest and highest version": [min(q["a or g fails"] for q in res.values()), max(q["a or g fails"] for q in res.values())]}


def record():
    """What a higher limit really cost: V9 and V10 on the same 160 older AI pages (point c), held to three calibrations. The line finder is another one from V10's file on."""
    out = []
    for f, v in (("v9", "v9"), ("v10", "v9"), ("v11", "v9"), ("v10", "v10"), ("v11", "v10")):
        d = json.loads((ROOT / f"results/{f}_pages.json").read_text())["models"][v]; n = lambda w: sum(int(d["ai_pages"][g][w].split("/")[0]) for g in ("onedm", "fonts_unseen", "constant", "vatr")); top = max((x["max"], k) for k, x in d["real_pages"].items() if k.startswith("cal_"))
        out.append({"version": v, "calibration pages": d["calibration_pages"], "highest calibration page": round(logit(top[0]), 2), "from": top[1], "limit": round(logit(d["page_threshold"]), 2), "caught of 160, clean": n("clean"), "photo": n("photo")})
    return out


def show(r):
    print(f"{r['real pages with an answer']} real pages, {r['people']} people, kinds {r['pages by kind']}; AI pages {r['AI pages by tool']}"); print("WARNING: the person of", r["pages whose person is not known"], "pages is not known; the people numbers are too kind") if r["pages whose person is not known"] else None
    print("ten highest pages:", r["the ten highest pages"], "by", r["people behind the ten highest pages"], "people"); T = [*r["AI pages by tool"], "mean of the tools"]; print(f"{'':34}{'limit':>7}{'over':>6}{'new/100':>9}" + "".join(f"{t[:22]:>24}" for t in T) + f"{'points':>8}")
    for n, q in r["limits"].items(): print(f"{n:34}{q['limit']:7.2f}{q['calibration people over it']:6}{q['of 100 new people over it']:9.2f}" + "".join(f"{100 * q['caught'][t]:23.1f}%" for t in T) + f"{q['points more than today']:+8.1f}  {q['reading']}")
    print("step of the upper tail", r["step of the upper tail"], "- 0.5 more divides the new people over the limit by about", r["0.5 more divides the new people over the limit by about"])


# ---- the illustration
FORMS = ("scan", "phone photo")


def made(kind, i, uji, fonts):
    import cv2
    import v18_letters_make as M
    if kind == "handwriting fonts": F = sorted(Path(fonts).glob("*.ttf")); return M.font_page(F[i % len(F)], M.TEXTS[i // len(F) % 2], tilt=.4, seed=i)
    if kind == "pasted pen letters": W = sorted(uji, key=lambda w: (not w.startswith("tst"), w)); return M.pasted_page(uji[W[i % len(W)]], M.TEXTS[i % 2], variants=1 + i % 3, jitter=(0, .05, .1)[i % 3], seed=i)
    import v18_letters as L
    import v18_letters_truth as T
    w = sorted(f.name[:5] for f in Path("data/csafe").glob("*_s01_pLND_r01.png"))[i * 6]; r = T.csafe(w, want=True)
    if r is None: return None
    g = cv2.imread(f"data/csafe/{w}_s01_pLND_r01.png", 0); a = L.estimate_skew_deg(L.binarize(L.even_ink(g))); h, b = g.shape; g = cv2.warpAffine(g, cv2.getRotationMatrix2D((b / 2, h / 2), a, 1), (b, h), borderValue=255) if abs(a) >= .3 else g
    return M.scan_pasted_page(g, r[1], r[2], M.TEXTS[1], seed=i)


def illustrate(uji_file, fonts, out, saved, n=60):
    import cv2
    import v18_judge as J
    import v18_letters_make as M
    from v18_photo import photo
    from v18_wrongly_accused import pages
    cv2.setNumThreads(1); w9 = J.V9_FILE; J.start((str(w9.with_suffix(".json")), str(w9))); D = J.D[0]; D._page_model[1].pop("min_sharpness", None)          # without the blur check, as the saved scores
    def score(g): v = D.analyze(g, kind="page"); return None if v.path != "page" or v.score is None else float(v.score)
    S = {w: q for w, q in json.loads(Path(saved).read_text()).items() if w != "w0468"}; again = []
    for w in sorted(S)[::40]: P = pages(w); again += [(S[w][f], score(P[f])) for f in FORMS]
    bad = sum((a is None) != (b is None) or (a is not None and abs(a - b) > 1e-4) for a, b in again); print("scored again:", len(again), "pages, different:", bad, flush=True)
    if bad: raise SystemExit("stopped: the saved scores are not V9's")
    uji, ai, lost = M.uji(uji_file), [], 0
    for kind in ("pasted pen letters", "pasted scanned letters", "handwriting fonts"):
        done = i = 0
        while done < n:
            g = made(kind, i, uji, fonts); i += 1
            if g is None: lost += 1; continue
            ai += [[kind, score(M.capture(g, "scan noise", seed=i))], [kind, score(photo(g, np.random.default_rng(1900 + i)))]]; done += 1
        print(kind, done, flush=True)
    Path(out).write_text(json.dumps({"scale": "probability", "real": [[w, "handwriting", q[f]] for w, q in S.items() for f in FORMS], "ai": ai})); print("pages that could not be made:", lost)


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="do", required=True); q = sub.add_parser("table"); q.add_argument("scores"); q.add_argument("--out"); sub.add_parser("people"); sub.add_parser("chance"); sub.add_parser("record"); q = sub.add_parser("illustrate"); [q.add_argument(a) for a in ("uji", "fonts", "scores")]; q.add_argument("--saved", default="outputs/v18/accused/scores.json"); o = ap.parse_args(argv)
    if o.do == "illustrate": return illustrate(o.uji, o.fonts, o.scores, o.saved)
    if o.do != "table": r = {"people": people, "chance": chance, "record": record}[o.do](); print(json.dumps(r, indent=1)); return r
    r = table(o.scores); show(r); r["more"] = people(r["step of the upper tail"])
    if o.out: Path(o.out).write_text(json.dumps(r | {"chance": chance(), "record": record()}, indent=1) + "\n")
    return r


if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]; main()
