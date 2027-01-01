"""Task AB, part 3: the same ways to set a limit in worlds they do not know, and how many soft phone photos it takes.   Assumptions: docs/v18_limit_plan.md      -> results/v18_limit_sim2.json"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom, norm, t as tdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v18_limit_sim as L  # noqa: E402

WORLDS = {"normal": (False, False), "heavy tail": (True, False), "step": (False, True), "step, heavy tail": (True, True)}          # heavy tail on photos, step in the middle


def people(r, n, heavy, step, photos=.55, ai=False, soft=False, harder=0., blurs=4):
    """true softness, measured softness, score, photo?, odd page?      soft: photos that are soft by themselves, one picture each"""
    ph = np.ones(n, bool) if soft else r.random(n) < photos; x0 = r.uniform(.4, .9, n) if soft else np.where(ph, r.uniform(.05, .7, n), np.clip(r.normal(.1, .06, n), 0, None)); add = np.array(L.ADD[:blurs]); x = np.clip(x0[:, None] + add, 0, 1.1); z = np.sqrt(.8) * r.normal(size=(n, 1)) + np.sqrt(.2) * r.normal(size=(n, len(add)))
    if heavy: z = np.where(ph[:, None], tdist.ppf(np.clip(norm.cdf(z), 1e-12, 1 - 1e-12), 4), z)
    s = (np.where(x > .55, -.5, -2.) if step else -2 + 2.5 * x ** 1.5) + (1 + .3 * x) * z * (1.3 if ai else 1) + ((3 - x) if ai else 0) + harder; odd = r.random(n) < .1; return x, np.clip(x + r.normal(0, .1, x.shape) + .4 * odd[:, None], 0, 1.4), s, ph, odd


def repeat(a):
    world, measured, n, reps = a; h, st = WORLDS[world]; r = np.random.default_rng(3); H, A = people(r, 20000, h, st), people(r, 20000, h, st, ai=True); i = 1 if measured else 0; cls = np.digitize(H[i], L.EDGES); P, Q = (np.repeat(q[3][:, None], 4, 1) for q in (H, A)); out = {}
    R = {w: [] for w in ("classes", "line", "model", "model, two tails")}
    for _ in range(reps):
        d = people(r, n, h, st)
        for w in R: f = L.fit(w, d[i], d[2], d[3]); hit = H[2] > f(np.minimum(H[i], 1.1), P); c = A[2] > f(np.minimum(A[i], 1.1), Q); R[w].append([hit[cls == k].mean() for k in range(4)] + [hit[H[4]].mean(), hit[~H[4]].mean(), c[~A[4], 0].mean(), c[A[4], 0].mean(), c[:, 3].mean()])
    for w, v in R.items(): v = np.array(v); C = v[:, :4]; out[w] = {"true rate by class, mean": C.mean(0).round(4).tolist(), "all four classes at most 2%": round(float((C <= .02).all(1).mean()), 3), "typical error (log2)": round(float(np.sqrt(np.mean(np.log2(np.maximum(C, .0005) / L.GOAL) ** 2))), 2), "odd pages, other pages: rate": v[:, 4:6].mean(0).round(4).tolist(), "AI caught unblurred: other pages, odd pages; all at 1 px": v[:, 6:9].mean(0).round(3).tolist()}
    return out


def photos(a):
    """True rate on naturally soft photos when N of them join the PC's 335 pages."""
    world, harder, N, reps = a; h, st = WORLDS[world]; r = np.random.default_rng(4); T = people(r, 40000, h, st, soft=True, harder=harder, blurs=1); R = {w: [] for w in ("classes", "model", "model, two tails", "soft photos alone")}
    for _ in range(reps):
        d, e = people(r, 335, h, st, photos=.56), people(r, max(N, 1), h, st, soft=True, harder=harder, blurs=1); x = np.concatenate([d[1].ravel(), e[1].ravel()[:N]]); s = np.concatenate([d[2].ravel(), e[2].ravel()[:N]]); p = np.concatenate([np.repeat(d[3], 4), e[3][:N]])
        for w in R:
            if w == "soft photos alone": R[w].append((T[2][:, 0] > L.top(e[2].ravel()[:N])).mean() if N else np.nan); continue
            f = L.fit(w, x[:, None], s[:, None], p); R[w].append((T[2] > f(np.minimum(T[1], 1.1), np.ones_like(T[1], bool))).mean())
    return {w: {"true rate, mean": round(float(np.mean(v)), 4), "9 in 10": np.percentile(v, (5, 95)).round(4).tolist() if N or w != "soft photos alone" else None, "between 0.5 and 2%": round(float(np.mean((np.array(v) >= .005) & (np.array(v) <= .02))), 3), "at most 2%": round(float(np.mean(np.array(v) <= .02)), 3)} for w, v in R.items()}


def checks(true, bound):
    """People needed so that a limit with this true rate is shown to be at most `bound` (95% sure) in 8 of 10 tries; and how many of them may be flagged."""
    for n in range(20, 6000):
        k = -1
        while beta.ppf(.95, k + 2, n - k - 1) <= bound: k += 1
        if k >= 0 and binom.cdf(k, n, true) >= .8: return {"people": n, "may be flagged": k}


def main():
    J = [(w, m, n, 300) for w in WORLDS for m in (False, True) for n in (168, 300, 400)]; K = [(w, d, N, 300) for w in WORLDS for d in (0., .5) for N in (0, 50, 100, 200, 300, 400, 600)]
    with ProcessPoolExecutor(4) as ex: A, B = list(ex.map(repeat, J)), list(ex.map(photos, K))
    res = {"ways in worlds the model does not know": {f"{w}, {'measured' if m else 'exact'} softness, {n} people": a for (w, m, n, _), a in zip(J, A)}, "soft photos that set the limit": {f"{w}, real soft photos score {d} higher, {N} soft photos": b for (w, d, N, _), b in zip(K, B)}, "people that check it: true rate 1%": {"at most 3%": checks(.01, .03), "at most 2%": checks(.01, .02)}, "true rate 0.5%": {"at most 3%": checks(.005, .03), "at most 2%": checks(.005, .02)}}
    Path("results/v18_limit_sim2.json").write_text(json.dumps(res, indent=1) + "\n"); return res


if __name__ == "__main__":
    r = main(); print(r["people that check it: true rate 1%"], r["true rate 0.5%"])
    for k, v in r["ways in worlds the model does not know"].items(): print(k); [print(f"    {w:17}", x["true rate by class, mean"], "all<=2%", x["all four classes at most 2%"], "err", x["typical error (log2)"], "odd/other", x["odd pages, other pages: rate"], "AI", x["AI caught unblurred: other pages, odd pages; all at 1 px"]) for w, x in v.items()]
    for k, v in r["soft photos that set the limit"].items(): print(k, {w: (x["true rate, mean"], x["9 in 10"], x["between 0.5 and 2%"], x["at most 2%"]) for w, x in v.items()})
