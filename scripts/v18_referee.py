"""Task Z (25): the referee. Which of the newest claims stand?   Rules: docs/v18_referee_plan.md

python scripts/v18_referee.py V18_page_scores.json        -> results/v18_referee.json (counts and ranges; no page names, no texts)"""
import json, sys
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import beta, norm

OUT = Path("results/v18_referee.json"); R = np.random.default_rng(25)


def exact(r, T, level=.95):
    """Range of a rate r seen over T texts, each text counted as one trial."""
    k, a = r * T, (1 - level) / 2; return [0. if k <= 0 else float(beta.ppf(a, k, T - k + 1)), 1. if k >= T else float(beta.ppf(1 - a, k + 1, T - k))]


def verdict(end, same, direction, up=True):
    """end: the unfavourable end of the range."""
    s = 1 if up else -1; return "STANDS" if s * end >= s * same else "WEAKENED" if s * end > s * direction else "FALLS"


def by_text(P, kind, part=""):
    """{text: caught, pages x readers}"""
    d = defaultdict(list); [d[p["text"]].append([x is not None and x > 0 for x in p["over the limit"]]) for p in P if p["kind"] == kind and part in p["page"]]; return {t: np.array(v, float) for t, v in d.items()}


def alike(d):
    """How alike pages of one text are (share of the spread between texts), and readers on one page."""
    g = [v.mean(1) for v in d.values() if len(v) > 1]
    if len(g) < 5: return None
    n = np.mean([len(x) for x in g]); m = np.concatenate(g).mean(); b, w = n * np.sum([(x.mean() - m) ** 2 for x in g]) / (len(g) - 1), np.sum([((x - x.mean()) ** 2).sum() for x in g]) / max(sum(len(x) - 1 for x in g), 1); return round(float((b - w) / (b + (n - 1) * w)), 2) if b + w else None


def paired(a, b):
    """Gap a - b over the same texts: mean, range (texts and readers drawn again), chance of such a gap by luck (all swaps inside pairs)."""
    t = sorted(set(a) & set(b)); A, B = (np.array([d[k].mean(0) for k in t]) for d in (a, b)); g = A - B; D = []
    for _ in range(10000): i, j = R.integers(0, len(t), len(t)), R.integers(0, 4, 4); D.append(g[i][:, j].mean())
    m = g.mean(1); S = np.array(list(product((1, -1), repeat=len(t))) if len(t) <= 14 else R.choice((1, -1), (20000, len(t)))) @ m / len(t); return {"pairs": len(t), "gap": round(float(m.mean()), 3), "range_95": np.percentile(D, (2.5, 97.5)).round(3).tolist(), "range_90": np.percentile(D, (5, 95)).round(3).tolist(), "a gap at least this large by luck": round(float((S >= m.mean() - 1e-9).mean()), 3), "15 points or more by luck": round(float((S >= .15 - 1e-9).mean()), 3)}


def normal_rate(p, T, pages, rho_text, rho_reader, n):
    """Simulated share caught: n tests x T texts (a text's mean over its pages and four readers). Hidden scores are normal; alike inside a text and between readers."""
    z = norm.ppf(p); u = R.normal(size=(n, T, 1, 1)); v = R.normal(size=(n, T, pages, 1)); e = R.normal(size=(n, T, pages, 4)); rest = max(rho_reader - rho_text, 0); return ((np.sqrt(rho_text) * u + np.sqrt(rest) * v + np.sqrt(1 - rho_text - rest) * e) < z).mean((2, 3))


LEVELS = (.95, .9, .85, .8, .75, .7, .6, .5)


def fair(T, pages, level, n=2000):
    """How often the method is wrong when the truth is known; worst of pages alike at 0.3 and 0.6."""
    w = {"true 'most' (0.85) FALLS": 0., "true 'nearly all' (0.98) FALLS": 0., "false 'nearly all' (0.88) STANDS": 0., "false 'most' (0.64) STANDS": 0.}
    for rho in (.3, .6):
        ends = lambda p: np.array([exact(float(r), T, level)[0] for r in normal_rate(p, T, pages, rho, .8, n).mean(1)])
        for k, v in zip(w, ((ends(.85) <= .5).mean(), (ends(.98) <= .5).mean(), (ends(.88) >= .9).mean(), (ends(.64) >= .66).mean())): w[k] = max(w[k], round(float(v), 3))
    return w


def pick_level(T, pages):
    """The widest range that keeps both promises of the plan: a true claim falls at most 1 time in 10, a false one stands at most 1 time in 20."""
    for level in LEVELS:
        w = fair(T, pages, level); v = list(w.values())
        if max(v[:2]) <= .1 and max(v[2:]) <= .05: return level, w
    return None, w


def fair_gap(level, n=600, T=12):
    """The same for "harder by 17 points" with 12 pairs: truth 0.97 against 0.80, and truth no gap (0.89 both). A text is hard or easy for both of its pages (alike at 0.5)."""
    def ends(p, q):
        out = []
        for _ in range(n):
            u = R.normal(size=(T, 1)); f = lambda x: ((np.sqrt(.5) * u + np.sqrt(.3) * R.normal(size=(T, 1)) + np.sqrt(.2) * R.normal(size=(T, 4))) < norm.ppf(x)).mean(1)
            g = f(p) - f(q); out.append(np.percentile(g[R.integers(0, T, (400, T))].mean(1), 50 * (1 - level)))
        return np.array(out)
    return {"true gap of 17 called FALLS": round(float((ends(.97, .8) <= 0).mean()), 3), "no gap, called more than FALLS": round(float((ends(.89, .89) > 0).mean()), 3)}


def limits():
    """How the 1% limit should be set: how many people, and what a new collection does to it."""
    out = {"people with one answered page each, so that 95 times in 100 the true rate stays under q when j - 1 of them may lie over the limit": {}}
    for q in (.01, .02, .03):
        for j in (1, 2, 4): n = next(n for n in range(j, 5000) if beta.cdf(q, j, n - j + 1) >= .95); out[next(iter(out))][f"q {q:.0%}, {j - 1} over"] = n
    new = {}
    for tau in (0., .3, .5):          # how far a collection's mean lies from the others, in units of the spread inside a collection
        F = []
        for _ in range(4000): m = R.normal(0, tau, 5); x = np.sort(np.concatenate([R.normal(a, 1, 77) for a in m]))[::-1]; F.append(norm.sf(x[3] - R.normal(0, tau)))
        new[f"shift {tau}"] = {"median": round(float(np.median(F)), 4), "1 in 10 is above": round(float(np.percentile(F, 90)), 4)}
    return out | {"limit from 5 collections (385 pages, 3 over), true rate in a SIXTH collection": new}


def looks(m, rho=.5):
    """The best of m gaps when nothing is true. One gap: 27 texts, two arms of two readers, rate 0.8; looks share the readers and real pages (alike at rho)."""
    a = normal_rate(.8, 27, 2, .45, .8, 4000).mean(1); sd = float(np.std(a)) * np.sqrt(2 * (1 - .6)); z = np.sqrt(rho) * R.normal(size=(20000, 1)) + np.sqrt(1 - rho) * R.normal(size=(20000, m)); best = z.max(1) * sd; return {"one gap, typical error": round(sd, 3), "best of them by luck, median": round(float(np.median(best)), 3), "1 time in 10 above": round(float(np.percentile(best, 90)), 3)}


def auc_range(a, n):
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a); se = np.sqrt((a * (1 - a) + (n - 1) * (q1 - a * a) + (n - 1) * (q2 - a * a)) / n ** 2); return {"auc": a, "pages a side": n, "error": round(float(se), 3), "range_95": [round(float(a + s * 1.96 * se), 3) for s in (-1, 1)]}


def main(src):
    P = json.load(open(src)); K = {"neat homework": ("homework", "neat"), "messy homework": ("homework", "messy"), "qwen, 8 steps": ("qwen, 8 steps", ""), "qwen, full steps": ("qwen, full steps", ""), "messy notebook": ("messy", ""), "redrawn": ("redrawn", "")}; D = {k: by_text(P, *v) for k, v in K.items()}; rate = {}
    for k, d in D.items(): r = float(np.mean([v.mean() for v in d.values()])); T = len(d); raw = np.array([x for v in d.values() for x in v]); rate[k] = {"pages": len(raw), "texts": T, "caught": round(float(raw.mean()), 3), "mean over texts": round(r, 3), "each reader": raw.mean(0).round(3).tolist(), "range_95 over texts": [round(x, 3) for x in exact(r, T)], "level that keeps the plan's promises": (L := pick_level(T, max(1, round(len(raw) / T))))[0], "its errors": L[1], "range used for the verdict": [round(x, 3) for x in exact(r, T, L[0] or .95)], "pages drawn again, 95% (too narrow)": np.percentile([raw[R.integers(0, len(raw), len(raw))].mean() for _ in range(4000)], (2.5, 97.5)).round(3).tolist(), "pages of a text alike": alike(d)}
    short = lambda p: p["page"].split("flux_")[-1]; fast, full, messy = ({short(p): np.array([[x is not None and x > 0 for x in p["over the limit"]]], float) for p in P if p["kind"] == k} for k in ("qwen, 8 steps", "qwen, full steps", "messy")); text = {short(p): p["text"] for p in P if p["kind"] == "qwen, 8 steps"}
    def pool(d): o = defaultdict(list); [o[text[k]].append(v[0]) for k, v in d.items() if k in text]; return {t: np.array(v) for t, v in o.items()}
    num = lambda d: {t.split("_")[-1]: v for p in P if p["kind"] == "homework" and d in p["page"] for t, v in [(p["page"], np.array([[x is not None and x > 0 for x in p["over the limit"]]], float))]}
    gap = {"neat homework minus messy homework": paired(num("neat"), num("messy")), "8 steps minus full steps, same prompts": paired(pool({k: v for k, v in fast.items() if k in full}), pool(full)), "neat notebook minus messy notebook, same prompts": paired(pool({k: v for k, v in fast.items() if k in messy}), pool(messy))}
    v9T = len({p["text"] for p in P if p["kind"] in ("homework", "messy", "redrawn")}); V9 = {"texts behind the 72 pages": v9T, "online, 0 of 72, upper end over texts": round(exact(0, v9T)[1], 3), "at the same 1% limit, 3 of 72, range over texts": [round(x, 3) for x in exact(3 / 72, v9T)], "today's readers at 1%, the 72 pages": round(float(np.mean([[x is not None and x > 0 for x in p["over the limit"]] for p in P if p["kind"] in ("homework", "messy", "redrawn")])), 3), "today's readers without a false alarm on 441 pages": [round(x / 72, 3) for x in (67, 57, 45, 60)]}
    ours = [float(np.mean([x is not None and x > 0 for p in P if p["text"] == t and p["kind"] in ("homework", "messy", "redrawn") for x in p["over the limit"]])) for t in {p["text"] for p in P if p["kind"] in ("homework", "messy", "redrawn")}]; V9["gap at the same limit, lowest end over texts"] = round(exact(float(np.mean(ours)), v9T)[0] - exact(3 / 72, v9T)[1], 3)
    fa = {"phone photos, mean 3.25 of 154 answered": {f"each page its own person": [round(x, 3) for x in exact(3.25 / 154, 154)], "two pages a person": [round(x, 3) for x in exact(3.25 / 154, 77)], "four pages a person": [round(x, 3) for x in exact(3.25 / 154, 38)]}, "scans and web pages, 0 of 126": [round(x, 3) for x in exact(0, 126)], "all answered, 4 of 386": [round(x, 3) for x in exact(4 / 386, 386)], "phone photos, rate at the limit": round(3.25 / 154, 4)}
    dec = {"worst mean AUC": auc_range(.57, 31), "FLUX.1 alone, sharp pages": auc_range(.67, 31), "31 pages, which true AUC gives 0.57 or less 1 time in 20": round(.57 + 1.645 * auc_range(.68, 31)["error"], 2)}
    ends = [("neat homework caught (98%)", rate["neat homework"]["range used for the verdict"][0], .9, .5, True), ("messy homework caught (81%)", rate["messy homework"]["range used for the verdict"][0], .66, .5, True), ("messy homework is harder (17 points)", gap["neat homework minus messy homework"]["range_95"][0], .15, 0, True), ("Qwen carries over (83%)", rate["qwen, 8 steps"]["range used for the verdict"][0], .7, .4, True), ("full steps: unrelated tools are caught (74%)", rate["qwen, full steps"]["range used for the verdict"][0], .7, .4, True), ("few steps do not explain it", gap["8 steps minus full steps, same prompts"]["range_95"][1], .2, .4, False), ("V9 online catches none of such pages", V9["online, 0 of 72, upper end over texts"], .05, .5, False), ("today's readers beat V9 at the same limit", V9["gap at the same limit, lowest end over texts"], .5, 0, True), ("1% false alarms, phone photos", fa["phone photos, mean 3.25 of 154 answered"]["two pages a person"][1], .02, .05, False), ("almost nothing left of a real decoder", dec["worst mean AUC"]["range_95"][1], .6, .7, False), ("redrawn pasted pages caught (95%)", rate["redrawn"]["range used for the verdict"][0], .9, .5, True)]
    res = {"rates": rate, "gaps": gap, "V9": V9, "false alarms": fa, "decoder copies": dec, "verdicts": {n: {"unfavourable end": round(e, 3), "verdict": verdict(e, s, d, up)} for n, e, s, d, up in ends}, "12 pairs: can any range decide 'harder'?": {f"range {l:.0%}": fair_gap(l) for l in (.95, .9, .8, .6)}, "limit": limits(), "best of many looks by luck": {f"{m} looks": looks(m) for m in (10, 15, 20)}}
    OUT.write_text(json.dumps(res, indent=1) + "\n"); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
