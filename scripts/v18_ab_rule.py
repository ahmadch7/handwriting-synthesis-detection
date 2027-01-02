"""Task 51: test versions A (student pages 7% of the real lines) and B (25%): which goes on?   Rule: docs/v18_ab_rule.md

python scripts/v18_ab_rule.py decide SCORES.json      prints the decision and every number
python scripts/v18_ab_rule.py simulate                how often the rule is wrong                  -> results/v18_ab_rule.json

SCORES.json: {"A": [reader, reader], "B": [reader, reader]}, readers in the same order of seeds. A reader: {"real": [[person, group, score], ...], "ai": [[tool, text, score], ...]}.
group: "student" (the 8 held-out people of the university notes) or "ordinary" (practice pages). One row a page, the SAME pages in the same order in all four. score: mean of the lines (null = no answer)."""
import json, sys
from pathlib import Path

import numpy as np

POINTS, FALSE, DRAWS, HARM, HARM_STEP = .08, .05, 2000, .60, .05


def quantile(s, w, q):
    """Weighted quantile from above: the lowest limit that at most q of the weight reaches."""
    o = np.argsort(-s); c = np.cumsum(w[o]) / w.sum(); i = int(np.searchsorted(c, q, side="right")); return float(s[o[min(i, len(o) - 1)]]) + 1e-9          # the first page that may not be flagged any more stands just below the limit


def weights(people, pw): u, i, n = np.unique(people, return_inverse=True, return_counts=True); return pw[i] / n[i]


def numbers(R, wp=None, wt=None):
    """One reader. catch: mean over the tools of the AI pages above the limit; above: how often a student page stands above an ordinary one (people weigh the same)."""
    r, y = R["real"], R["ai"]; w = weights(r["person"], np.ones(len(r["people"])) if wp is None else wp); st = r["student"]; a = np.ones(len(y["score"])) if wt is None else wt[y["text"]]; use = w > 0
    lim = max(quantile(r["score"][k & use], w[k & use], FALSE) for k in (~st, st)); hit = (y["score"] >= lim).astype(float); T = [k for k in range(len(y["tools"])) if a[y["tool"] == k].sum() > 0]; catch = float(np.mean([np.average(hit[y["tool"] == k], weights=a[y["tool"] == k]) for k in T]))
    s, ws, o, wo = r["score"][st & use], w[st & use], r["score"][~st & use], w[~st & use]; i = np.argsort(o); c = np.r_[0, np.cumsum(wo[i])]; lo, hi = np.searchsorted(o[i], s, "left"), np.searchsorted(o[i], s, "right"); above = float((ws * (c[lo] + c[hi]) / 2).sum() / (ws.sum() * wo.sum())); return catch, above, lim


def load(d):
    """Arrays; a page without an answer: nobody is flagged (lowest score), an AI page is missed."""
    first = d["A"][0]; people = sorted({str(p[0]) for p in first["real"]}); texts = sorted({str(p[1]) for p in first["ai"]}); tools = sorted({str(p[0]) for p in first["ai"]}); out = {}
    for v in "AB":
        out[v] = []
        for R in d[v]:
            if [p[:2] for p in R["real"]] != [p[:2] for p in first["real"]] or [p[:2] for p in R["ai"]] != [p[:2] for p in first["ai"]]: raise SystemExit("stopped: the four readers were not judged on the same pages in the same order")
            f = lambda q: np.array([-np.inf if p[2] is None else float(p[2]) for p in q]); g = lambda s: np.where(np.isinf(s), -1e9, s); out[v].append({"real": {"person": np.array([people.index(str(p[0])) for p in R["real"]]), "people": people, "student": np.array([p[1] == "student" for p in R["real"]]), "score": g(f(R["real"]))}, "ai": {"tool": np.array([tools.index(str(p[0])) for p in R["ai"]]), "tools": tools, "text": np.array([texts.index(str(p[1])) for p in R["ai"]]), "texts": texts, "score": g(f(R["ai"]))}})
    if len(out["A"]) != len(out["B"]) or len(out["A"]) < 2: raise SystemExit("stopped: two readers of each version are needed")
    return out


def decide(d, draws=DRAWS, seed=51):
    D = load(d); n = len(D["A"]); N = {v: np.array([numbers(R) for R in D[v]]) for v in "AB"}; r = np.random.default_rng(seed); first = D["A"][0]; np_, nt = len(first["real"]["people"]), len(first["ai"]["texts"]); stu = np.array([first["real"]["student"][first["real"]["person"] == i].any() for i in range(np_)]); S, O = np.flatnonzero(stu), np.flatnonzero(~stu); B = []
    for _ in range(draws):          # people and texts are drawn again; the same draw for all four readers, so that only the difference is left
        wp = np.zeros(np_); [np.add.at(wp, r.choice(k, len(k)), 1) for k in (S, O)]; wt = np.bincount(r.integers(0, nt, nt), minlength=nt).astype(float); q = {v: np.mean([numbers(R, wp, wt)[:2] for R in D[v]], 0) for v in "AB"}; B.append(q["B"] - q["A"])
    B = np.array(B); rng = lambda x: np.percentile(x, (5, 95)).round(3).tolist(); each = (N["B"] - N["A"])[:, :2]; c, h = each.mean(0); rc, rh = rng(B[:, 0]), rng(B[:, 1]); a = N["A"][:, 1].mean()
    clear = abs(c) >= POINTS and rc[0] * rc[1] > 0 and (np.sign(each[:, 0]) == np.sign(c)).all(); harm = a >= HARM and h <= -HARM_STEP and rh[1] < 0 and (each[:, 1] < 0).all() and c > -POINTS
    win, why = ("B", "B catches clearly more AI pages at a limit that spares both groups") if clear and c > 0 else ("A", "A catches clearly more AI pages at a limit that spares both groups") if clear else ("B", "under A real student pages stand above ordinary ones, under B clearly less, and B costs less than 8 points") if harm else ("A", "no difference that counts: the smaller change wins, 7%")
    return {"decision": win, "why": why, "catch, mean of the tools: A, B, each reader": [N[v][:, 0].round(3).tolist() for v in "AB"], "B minus A": [round(float(c), 3), rc], "student above ordinary page (0.5 = harmless): A, B, each reader": [N[v][:, 1].round(3).tolist() for v in "AB"], "B minus A ": [round(float(h), 3), rh], "limits": [N[v][:, 2].round(4).tolist() for v in "AB"]}


def made(r, better=0., harm_a=0., noise=.25):
    """Scores as log-odds. 120 ordinary people with one page, 8 students with 18, two left-out tools with 48 pages and 27 texts, 40 AI pages in students' hands. A page keeps 80% of its own luck in all readers."""
    P = [[f"o{i}", "ordinary"] for i in range(120)] + [[f"s{i // 18}", "student"] for i in range(144)]; Y = [[t, f"{t}{i % 27}"] for t in ("one", "two") for i in range(48)] + [["hands", f"h{i}"] for i in range(40)]; stu = np.array([p[1] == "student" for p in P]); own = r.normal(0, 1., 128)[np.array([int(p[0][1:]) + 120 * (p[1] == "student") for p in P])]; pr, text = r.normal(0, .9, len(P)), r.normal(0, 1.2, 200); pa = text[[__import__("zlib").crc32(y[1].encode()) % 200 for y in Y]] + r.normal(0, 1.4, len(Y)); d = {}
    for v in "AB":
        d[v] = []
        for _ in range(2): real = -3 + own + pr + r.normal(0, .5, len(P)) + stu * (harm_a if v == "A" else 0.) + r.normal(0, noise); ai = .8 + pa + r.normal(0, .7, len(Y)) + (better if v == "B" else 0.) + r.normal(0, noise); d[v].append({"real": [[*p, float(s)] for p, s in zip(P, real)], "ai": [[*y, float(s)] for y, s in zip(Y, ai)]})
    return d


def _sim(j): b, h, s = j; x = decide(made(np.random.default_rng([51, s]), b, h), draws=200); return x["decision"], x["B minus A"][0], x["why"][:12]


def simulate():
    from multiprocessing import Pool
    res = {}
    with Pool(1) as p:
        for name, b, h in (("no difference", 0., 0.), ("B better by about 5 points", .35, 0.), ("B better by about 10 points", .7, 0.), ("B better by about 15 points", 1.05, 0.), ("A better by about 10 points", -.7, 0.), ("A lifts students a little (0.5 log-odds)", 0., .5), ("A lifts students much (1.5 log-odds)", 0., 1.5)):
            o = p.map(_sim, [(b, h, s) for s in range(200)]); res[name] = {"B chosen": round(float(np.mean([x[0] == "B" for x in o])), 3), "true-looking mean difference in points": round(100 * float(np.mean([x[1] for x in o])), 1), "spread of the difference": round(100 * float(np.std([x[1] for x in o])), 1)}; print(name, res[name], flush=True)
    Path("results/v18_ab_rule.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "decide": print(json.dumps(decide(json.loads(Path(sys.argv[2]).read_text())), indent=1))
    else: simulate()
