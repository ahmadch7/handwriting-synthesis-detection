"""Task AB, part 1: how should a limit over softness be set, and how many people does it take?   Assumptions: docs/v18_limit_plan.md      -> results/v18_limit_sim.json

python scripts/v18_limit_sim.py [V18_page_scores.json]"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import beta, norm, t as tdist

ADD, EDGES, GOAL, GRID = (0., .25, .5, .8), (.25, .5, .75), .01, np.linspace(0, 1.1, 56); WAYS = ("one", "classes", "line", "model", "model, two tails")


def people(r, n, heavy=False, photos=.55, ai=False):
    """softness and score of n people x 4 blurs, and who sent a photo"""
    ph = r.random(n) < photos; x0 = np.where(ph, r.uniform(.05, .7, n), np.clip(r.normal(.1, .06, n), 0, None)); x = np.clip(x0[:, None] + np.array(ADD), 0, 1.1); z = np.sqrt(.8) * r.normal(size=(n, 1)) + np.sqrt(.2) * r.normal(size=(n, 4))
    if heavy: z = np.where(ph[:, None], tdist.ppf(np.clip(norm.cdf(z), 1e-12, 1 - 1e-12), 4), z)
    return x, -2 + 2.5 * x ** 1.5 + (1 + .3 * x) * z * (1.3 if ai else 1) + ((3 - x) if ai else 0), ph


def top(s, q=GOAL):
    """The score that a share q of these lies over; with few pages the highest one."""
    return np.sort(s)[::-1][int(q * len(s))] if len(s) else np.inf


def up(y): return np.maximum.accumulate(y)


def fit(way, x, s, ph):
    """limit(softness, photo?) as a function."""
    X, S, P = x.ravel(), s.ravel(), np.repeat(ph, x.shape[1])
    if way == "one": v = top(s[:, 0]); return lambda a, p: np.full(a.shape, v)
    if way in ("classes", "line"):
        k = np.digitize(X, EDGES); L = np.array([top(S[k == i]) for i in range(4)]); W = np.array([(np.digitize(x, EDGES) == i).any(1).sum() for i in range(4)]); ok = np.isfinite(L) & (W > 0)
        if way == "classes": L = up(np.where(ok, L, -np.inf)); return lambda a, p: L[np.digitize(a, EDGES)]
        c = np.polyfit(np.array([X[k == i].mean() for i in range(4) if ok[i]]), L[ok], 1, w=np.sqrt(W[ok])) if ok.sum() > 1 else (0, L[ok][0]); G = up(np.polyval(c, GRID)); return lambda a, p: np.interp(a, GRID, G)
    c = np.polyfit(X, S, 2); e = S - np.polyval(c, X); d = np.polyfit(X, np.abs(e), 1); sd = lambda a: np.maximum(np.polyval(d, a), .05); z = e / sd(X)
    if way == "model": q = top(z); G = up(np.polyval(c, GRID) + q * sd(GRID)); return lambda a, p: np.interp(a, GRID, G)
    Q = [top(z[P == b]) if (P == b).any() else top(z) for b in (False, True)]; G = [up(np.polyval(c, GRID) + q * sd(GRID)) for q in Q]; return lambda a, p: np.where(p, np.interp(a, GRID, G[1]), np.interp(a, GRID, G[0]))


def world(heavy):
    r = np.random.default_rng(99); H, A = people(r, 20000, heavy), people(r, 20000, heavy, ai=True); return H, A


def repeat(a):
    """One setting: 400 draws of the people behind the limit."""
    heavy, n, extra, seed, reps = a; r = np.random.default_rng(seed); (hx, hs, hp), (ax, as_, ap) = world(heavy); cls = np.digitize(hx, EDGES); PH, AP = np.repeat(hp[:, None], 4, 1), np.repeat(ap[:, None], 4, 1); R = {w: [] for w in WAYS}; sharp = np.sort(hs[:, 0])[::-1]; soft1 = (ax[:, 3] > 0)
    for _ in range(reps):
        d = people(r, n, heavy)
        if extra:
            more = [people(r, k, heavy, p) for k, p in extra]; d = tuple(np.concatenate([d[i]] + [m[i] for m in more]) for i in range(3))
        for w in WAYS:
            f = fit(w, *d); hit = hs > f(hx, PH); c = as_ > f(ax, AP); rate0 = hit[:, 0].mean(); R[w].append([hit[cls == i].mean() for i in range(4)] + [rate0, c[:, 0].mean(), c[:, 3].mean(), (as_[:, 0] > sharp[min(int(rate0 * len(sharp)), len(sharp) - 1)]).mean()])
    out = {}
    for w, v in R.items():
        v = np.array(v); C = v[:, :4]; out[w] = {"true rate by class, mean": C.mean(0).round(4).tolist(), "range of 9 in 10": [np.percentile(C[:, i], (5, 95)).round(4).tolist() for i in range(4)], "between 0.5 and 2%, by class": ((C >= .005) & (C <= .02)).mean(0).round(3).tolist(), "all four classes at most 2%": round(float((C <= .02).all(1).mean()), 3), "typical error (log2 of rate / goal)": round(float(np.sqrt(np.mean(np.log2(np.maximum(C, .0005) / GOAL) ** 2))), 2), "unblurred: rate, AI caught, 1 px caught": v[:, 4:7].mean(0).round(3).tolist(), "AI caught unblurred, 9 in 10": np.percentile(v[:, 5], (5, 95)).round(3).tolist(), "one limit at the same unblurred rate would catch": round(float(v[:, 7].mean()), 3)}
    return out


def need(q_lo, q_hi):
    """People for one limit (one page each) so that the true rate lies in the range 9 times in 10."""
    for n in range(20, 5000, 10):
        k = int(GOAL * n); b = beta(k + 1, n - k)
        if b.cdf(q_hi) - b.cdf(q_lo) >= .9: return n


def main():
    J = [(h, n, None, 7, 400) for h in (False, True) for n in (50, 100, 200, 300, 400)] + [(h, 168, e, 8, 400) for h in (False, True) for e in (None, [(300, 0.)], [(300, 1.)], [(150, 0.), (150, 1.)])]; names = [f"{'heavy tail' if h else 'normal'}, {n} people" + ("" if e is None else " + 300 " + ("scans" if e == [(300, 0.)] else "photos" if e == [(300, 1.)] else "half and half")) for h, n, e, _, _ in J]
    with ProcessPoolExecutor(4) as ex: R = dict(zip(names, ex.map(repeat, J)))
    one = {f"{n} people": {"over the limit allowed": int(GOAL * n), "true rate, 9 in 10": [round(float(beta.ppf(p, int(GOAL * n) + 1, n - int(GOAL * n))), 4) for p in (.05, .95)]} for n in (20, 50, 100, 168, 200, 400, 1000)}; res = {"a. one limit, one page a person, goal 1%": one | {"people needed for 0.5 to 2% in 9 of 10": need(.005, .02)}, "b and d. ways": R}
    if len(sys.argv) > 1:
        P = json.load(open(sys.argv[1])); S = np.array([[np.nan if x is None else x for x in p["over the limit"]] for p in P], float); res["c. the PC's 140 AI pages: caught if the limit were higher by"] = {str(d): round(float(np.mean(np.nan_to_num(S, nan=-99) > d)), 3) for d in (0, .1, .25, .5, .78, 1., 1.5)}
    r = np.random.default_rng(5); eff = {}          # one page blurred four ways: how many independent pages is that worth?
    for n in (100, 300): v = []; w = []; X = world(False)[0]; i = np.digitize(X[0], EDGES) == 2; [(v.append((X[1][i] > top(s[np.digitize(x, EDGES) == 2])).mean()), w.append((np.digitize(x, EDGES) == 2).sum())) for x, s, _ in (people(r, n) for _ in range(400))]; k = np.mean(w); var = np.var(v); eff[f"{n} people"] = {"pages in class 3": round(float(k)), "spread of the true rate": round(float(np.sqrt(var)), 4), "spread if all pages were other people": round(float(np.sqrt(beta.var(int(GOAL * k) + 1, k - int(GOAL * k)))), 4)}
    res["a. one page blurred four ways"] = eff; Path("results/v18_limit_sim.json").write_text(json.dumps(res, indent=1) + "\n"); return res


if __name__ == "__main__":
    main()
