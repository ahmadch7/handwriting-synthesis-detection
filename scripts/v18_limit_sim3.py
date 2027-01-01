"""Task AB, part 4: from how many people on is "no verdict under this sharpness" safe?   Assumptions: docs/v18_limit_plan.md      -> results/v18_limit_sim3.json"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ADD, WORLDS, KS, PARTS = np.array([0., .25, .5, .8, 1.6]), ("normal", "flat", "steep", "step"), (10, 20, 30, 50, 80, 120), (.3, .5, .7); TOP = 1.9


def people(r, n, world):
    """true softness, measured softness, score; nan where the page gives no answer"""
    ph = r.random(n) < .55; x = np.clip(np.where(ph, r.uniform(.05, .7, n), np.clip(r.normal(.1, .06, n), 0, None))[:, None] + ADD, 0, TOP); c = 2.5 * np.minimum(x, 1) ** 1.5 + {"normal": 2.5 * np.maximum(x, 1) ** 1.5 - 2.5, "flat": 0., "steep": 7.5 * np.maximum(x - 1, 0), "step": 1.5 * (x > 1.2)}[world]
    s = -2 + c + (1 + .3 * x) * (np.sqrt(.8) * r.normal(size=(n, 1)) + np.sqrt(.2) * r.normal(size=x.shape)); s[r.random(x.shape) > np.clip(1 - .9 * (x - .5) / (TOP - .5), .1, 1)] = np.nan; return x, np.clip(x + r.normal(0, .1, x.shape), 0, None), s


def repeat(a):
    world, n, goal, reps = a; r = np.random.default_rng(6); _, hm, hs = people(r, 60000, world); ok = np.isfinite(hs); m, s = hm[ok], hs[ok]; one = np.isfinite(hs[:, 3]); R = {}
    for _ in range(reps):
        _, x, y = people(r, n, world); g = np.isfinite(y); X, Y = x[g], y[g]; c = np.polyfit(X, Y, 2); e = Y - np.polyval(c, X); d = np.polyfit(X, np.abs(e), 1); sd = lambda q: np.maximum(np.polyval(d, q), .1); z = np.sort(e / sd(X))[::-1]; grid = np.linspace(0, 2.2, 80); lim = np.maximum.accumulate(np.polyval(c, grid) + z[int(goal * len(z))] * sd(grid)); hit = s > np.interp(m, grid, lim)
        softest = np.sort(np.where(g, x, -1).max(1))[::-1]
        for name, k in [(f"{k} people", k) for k in KS if k <= n] + [(f"{p:.0%} of the people", int(p * n)) for p in PARTS]:
            cut = softest[k - 1]; edge = (m <= cut) & (m > cut * .9); R.setdefault(name, []).append((hit[edge].mean(), (hm[one, 3] > cut).mean(), cut))
    return {k: {"rate at the edge, mean": round(float(np.mean([q[0] for q in v])), 4), "9 in 10 under": round(float(np.percentile([q[0] for q in v], 90)), 4), "safe": bool(np.mean([q[0] for q in v]) <= 1.5 * goal and np.percentile([q[0] for q in v], 90) <= 3 * goal), "pages at 1 pixel without a verdict": round(float(np.mean([q[1] for q in v])), 3), "cut at softness": round(float(np.mean([q[2] for q in v])), 2)} for k, v in R.items()}


def main():
    J = [(w, n, g, 300) for g in (.05, .01) for n in (95, 200, 300, 500) for w in WORLDS]
    with ProcessPoolExecutor(4) as ex: A = dict(zip([j[:3] for j in J], ex.map(repeat, J)))
    res = {f"goal {g:.0%}, {n} people": {k: {"safe in": [w for w in WORLDS if A[w, n, g][k]["safe"]], **{w: A[w, n, g][k] for w in WORLDS}} for k in A["normal", n, g]} for g in (.05, .01) for n in (95, 200, 300, 500)}; Path("results/v18_limit_sim3.json").write_text(json.dumps(res, indent=1) + "\n"); return res


if __name__ == "__main__":
    for s, v in main().items():
        print(s); [print(f"   {k:20} safe in {len(x['safe in'])} of 4 {x['safe in']}", "edge", [x[w]["rate at the edge, mean"] for w in WORLDS], "90%", [x[w]["9 in 10 under"] for w in WORLDS], "lost at 1 px", x["normal"]["pages at 1 pixel without a verdict"], "cut", x["normal"]["cut at softness"]) for k, x in v.items()]
