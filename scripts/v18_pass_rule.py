"""V18 Task V: how often do bad and good detectors pass the V18 rule by luck? Plan: docs/v18_pass_rule_plan.md.

python scripts/v18_pass_rule.py            -> results/v18_pass_rule.json     (about a minute on 4 cores, numpy only)
Nothing here reads a page, a model or the sealed prompts."""
import json, math, sys
from pathlib import Path
from statistics import NormalDist
from concurrent.futures import ProcessPoolExecutor
import numpy as np

ND, OUT = NormalDist(), Path("results/v18_pass_rule.json")
T = 1000 if "--quick" in sys.argv else 10000                                        # simulated tests per cell
POINTS = list("abcdghijklm")
WORN = set("abcdgi")                             # points that a changed-until-it-passed version gets for free
OLD_REAL = [1] * 1300 + [2] * 400 + [5] * 141 + [10] * 53 + [31] + [17] * 21 + [4]      # pages per person, 3,727 in total
OLD_C, V9_C = [(1, .92, .85, 1), (1, .92, .80, 1)], [(1, .85, .65, 1), (1, .875, .475, 1)]
#        people, phone people, people after blur 2 (None = as people), older tools, new tools, pasted
DET = {
    "bad: accuses people":       (.03,   .03,   None, OLD_C, .75, .75),
    "bad: accuses phone photos": (.001,  .05,   None, OLD_C, .75, .75),
    "bad: flags blurred pages":  (.001,  .001,  .07,  OLD_C, .75, .75),
    "bad: blind to new tools":   (.001,  .001,  None, OLD_C, .11, .60),
    "bad: weak on new tools":    (.001,  .001,  None, OLD_C, .25, .60),
    "V9 trained again":          (.001,  .001,  .07,  V9_C,  .03, .35),
    "good":                      (.001,  .001,  None, OLD_C, .60, .60),
    "very good":                 (.0003, .0003, None, OLD_C, .75, .75),
}
BAD = [d for d in DET if d.startswith("bad")] + ["V9 trained again"]
# Added after the first count: three faults that the first list forgot, so that points b, c and h get a fair hearing
EXTRA = {
    "bad: forgets older tools (V12)": (.001, .001, None, [(1, .65, .20, .975), (1, .55, .15, .975)], .60, .60),
    "bad: loses pasted letters":      (.001, .001, None, OLD_C, .60, .30),
    "bad: flags print":               (.001, .001, None, OLD_C, .60, .60),
}
logit = lambda p: math.log(p / (1 - p))
sig = lambda x: 1 / (1 + np.exp(-x))
grid = (np.arange(4000) + .5) / 4000
U = np.array([ND.inv_cdf(x) for x in grid])                      # quantiles of the person part


def phi(x): return .5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


def any_of(t, rho, pages):
    """Share of people with at least one of `pages` pages above t."""
    return float(np.mean(1 - phi((t - math.sqrt(rho) * U) / math.sqrt(1 - rho)) ** pages))


def limit(q, rho, pages=3):
    """The limit at which a share q of people has at least one of `pages` pages flagged."""
    lo, hi = -2., 9.
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if any_of(mid, rho, pages) > q else (lo, mid)
    return hi


def real(rng, t, rho, sizes, trials):
    """Number of flagged pages in each trial; sizes = pages per person."""
    n, out = np.asarray(sizes), np.zeros(trials, int)
    for k in np.unique(n):
        m = int((n == k).sum())
        for a in range(0, trials, 500):
            b = min(500, trials - a)
            p = 1 - _phi(( t - math.sqrt(rho) * rng.standard_normal((b, m))) / math.sqrt(1 - rho))
            out[a:a + b] += rng.binomial(k, p).sum(1)
    return out


_X = np.linspace(-12, 12, 24001); _Y = phi(_X)
def _phi(x): return np.interp(x, _X, _Y)


def tools(rng, typical, tau, trials, n=1):
    return sig(logit(typical) + tau * rng.standard_normal((trials, n)))


def points(rng, d, rho=.8, tau=1.35, people=100, prompts=80, v9=(140, 134), both=False, trials=T):
    q, qp, qb, old, new, paste = {**DET, **EXTRA}[d]
    t, tp = limit(q, rho), limit(qp, rho); r = {}
    r["a"] = real(rng, limit(q, rho), rho, OLD_REAL, trials) == 0
    r["b"] = real(rng, limit(.02 if d == "bad: flags print" else .002, rho, 1), rho, [2] * 301, trials) <= 3      # a guess: 1 in 500 for every detector, nobody is bad here
    r["g"] = real(rng, t, rho, [3] * 250, trials) <= 1
    # c: 4 tools x 40 pages; a page that is hard is hard in both forms
    hard = rng.standard_normal((trials, 4, 40)); got = []
    for form in old:
        th = np.array([ND.inv_cdf(min(p, .9995)) for p in form])[None, :, None]
        got.append((math.sqrt(.5) * hard + math.sqrt(.5) * rng.standard_normal(hard.shape) < th).sum((1, 2)))
    r["c"] = (got[0] >= max(130, v9[0] + 1)) & (got[1] >= max(124, v9[1] + 1))
    own, web = rng.binomial(7, tools(rng, new, tau, trials)[:, 0]), rng.binomial([5] * 7 + [4], tools(rng, new, tau, trials, 8)).sum(1)
    r["d"] = (own + web >= 10) & (web >= 8)
    r["i"] = rng.binomial(6, tools(rng, new, tau, trials)[:, 0]) >= 3
    # h and m: the same 80 pages for V9 and the new detector, half of a page's difficulty shared
    hp = rng.standard_normal((trials, 80)); one = lambda p: (math.sqrt(.5) * hp + math.sqrt(.5) * rng.standard_normal(hp.shape) < ND.inv_cdf(p)).sum(1)
    mine, his = one(paste), one(.35)
    r["h"] = (mine >= 40) & (mine > his); r["m"] = mine >= his
    # j and k: the same sealed people, plain and blurred
    if both: groups = [(t, 1, people), (tp, 2, people)]
    else: groups = [(t, 3, people - people // 2), (tp, 3, people // 2)]
    j, k = np.ones(trials, bool), np.ones(trials, bool); tb = None if qb is None else limit(qb, rho)
    shared = rng.standard_normal((trials, people))
    for i, (lim, m, n) in enumerate(groups):
        u = shared if both else (shared[:, :n] if i == 0 else shared[:, -n:])
        s = math.sqrt(rho) * u[:, :, None] + math.sqrt(1 - rho) * rng.standard_normal((trials, n, m))
        j &= ~(s > lim).any((1, 2))
        for step in (1, 2):                      # blurring moves a page's score a little, and by more if the detector takes "soft" for AI
            l2 = lim if tb is None or step == 1 else min(lim, tb)
            k &= ~(math.sqrt(.95) * s + math.sqrt(.05) * rng.standard_normal(s.shape) > l2).any((1, 2))
    r["j"], r["k"] = j, k
    r["l"] = rng.binomial(prompts, tools(rng, new, tau, trials)[:, 0]) >= math.ceil(.4 * prompts)
    return r


SENS = {"person part 50%": dict(rho=.5), "person part 95%": dict(rho=.95), "tool spread 0.8": dict(tau=.8), "tool spread 2.0": dict(tau=2.), "V9 counted 71 / 71": dict(v9=(71, 71)),
        "every person scan + 2 photos": dict(both=True)}


def cell(job):
    name, i = job
    return points(np.random.default_rng([20261231, i]), job[0][1], **(SENS[name[0]] if name[0] else {}))


def overall(r, worn, without=""):
    ok = np.ones(len(r["a"]), bool)
    for p in POINTS:
        if p not in without and not (worn and p in WORN): ok &= r[p]
    return float(ok.mean())


def upper(k, n, conf=.95):
    """One-sided upper limit for a share, k of n seen."""
    lo, hi = 0., 1.
    for _ in range(60):
        p = (lo + hi) / 2; c = sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))
        lo, hi = (p, hi) if c > 1 - conf else (lo, p)
    return hi


def main():
    rng = np.random.default_rng(20261231); R = {"trials": T}
    assert sum(OLD_REAL) == 3727, sum(OLD_REAL)
    jobs = [(name, d) for name in [None, *SENS] for d in DET]
    with ProcessPoolExecutor(4) as ex: done = dict(zip(jobs, ex.map(cell, zip(jobs, range(len(jobs))))))
    base = {d: done[None, d] for d in DET}
    R["old_real_people"] = len(OLD_REAL)
    R["each_point"] = {d: {p: round(float(base[d][p].mean()), 4) for p in POINTS} for d in DET}
    R["whole_rule"] = {d: {"fresh": overall(base[d], 0), "worn": overall(base[d], 1)} for d in DET}
    R["gain_without_point"] = {p: {d: {v: round(overall(base[d], w, p) - overall(base[d], w), 4) for v, w in (("fresh", 0), ("worn", 1))} for d in BAD} for p in POINTS}
    R["m_fails_although_h_passes"] = int(sum((base[d]["h"] & ~base[d]["m"]).sum() for d in DET))
    R["sensitivity"] = {}
    for name in SENS:
        x = {d: done[name, d] for d in DET}
        R["sensitivity"][name] = {d: {"fresh": overall(x[d], 0), "worn": overall(x[d], 1), "c": round(float(x[d]["c"].mean()), 3), "j": round(float(x[d]["j"].mean()), 3), "k": round(float(x[d]["k"].mean()), 3), "l": round(float(x[d]["l"].mean()), 3)} for d in DET}
    # people: 0 flagged among n, by the true share of people flagged; and with people who come in groups of 10 (one class, one phone, one paper)
    R["zero_flagged"] = {}
    for q in (.0003, .001, .002, .005, .01, .02, .03, .05):
        g = rng.beta(q * 9, (1 - q) * 9, (200000, 30)) if q >= .001 else None        # share inside a group: ICC 0.1
        R["zero_flagged"][str(q)] = {str(n): {"alone": round((1 - q) ** n, 4), **({"groups of 10": round(float(np.prod((1 - g[:, :n // 10]) ** 10, 1).mean()), 4)} if g is not None and n <= 300 else {})} for n in (20, 50, 100, 150, 200, 300, 600, 1000)}
    R["people_needed_for_5_percent"] = {str(q): math.ceil(math.log(.05) / math.log(1 - q)) for q in (.005, .01, .02, .03, .05, .1)}
    R["pages_per_person"] = {str(rho): {str(m): round(any_of(limit(.02, rho, 1), rho, m), 4) for m in (1, 2, 3, 5, 10)} for rho in (.5, .8, .95)}
    R["allowed_by_0_or_1_flagged"] = {str(n): [round(upper(0, n), 4), round(upper(1, n), 4)] for n in (10, 20, 25, 50, 100, 150, 200, 300, 600, 1500)}
    R["catch_at_least"] = {f"{k} of {n}": round(1 - upper(n - k, n), 3) for k, n in ((32, 80), (40, 80), (48, 80), (64, 160))}
    # never-seen tools
    rules = {"one tool, 40%": (1, lambda x: x[:, 0] >= .4), "two tools, both 40%": (2, lambda x: x.min(1) >= .4), "two tools, average 40%": (2, lambda x: x.mean(1) >= .4),
             "two tools, first 40%, second 20%": (2, lambda x: (x[:, 0] >= .4) & (x[:, 1] >= .2)), "three tools, all 40%": (3, lambda x: x.min(1) >= .4), "three tools, average 40% and none under 20%": (3, lambda x: (x.mean(1) >= .4) & (x.min(1) >= .2)),
             "first 40%, and two of three 40%": (3, lambda x: (x[:, 0] >= .4) & ((x >= .4).sum(1) >= 2))}
    R["tool_rules"] = {str(tau): {k: {str(p): round(float(f(rng.binomial(80, tools(rng, p, tau, T * 5, n)) / 80).mean()), 3) for p in (.03, .11, .25, .40, .60, .75)} for k, (n, f) in rules.items()} for tau in (.8, 1.35, 2.)}
    # more than V9 by luck: counts on the same 160 pages, and a lead of at least 2 standard errors of the paired difference
    lead = {}
    for d in ("V9 trained again", "good"):
        hard = rng.standard_normal((T, 4, 40)); draw = lambda form: (math.sqrt(.5) * hard + math.sqrt(.5) * rng.standard_normal(hard.shape) < np.array([ND.inv_cdf(min(p, .9995)) for p in form])[None, :, None]).reshape(T, -1)
        a, b = draw(DET[d][3][0]), draw(V9_C[0]); up, down = (a & ~b).sum(1), (b & ~a).sum(1)
        lead[d] = {"more than V9": round(float((up > down).mean()), 3), "lead of 2 standard errors": round(float((up - down > 2 * np.sqrt(np.maximum(up + down, 1))).mean()), 3)}
    R["lead_over_v9_clean"] = lead
    R["several_tries"] = {str(p): {str(k): round(1 - (1 - p) ** k, 3) for k in (1, 2, 3, 5, 10)} for p in (.05, .1, .2)}
    # n: files that Python and browser cut differently (2 of 168), times the chance that this moves the answer across the limit
    R["point_n_fails"] = {f"{n} files": {str(c): round(1 - (1 - 2 / 168 * c) ** n, 3) for c in (.001, .01, .05)} for n in (500, 5000)}
    # Added after the first count (see the plan): forgotten faults, groups of points, the sealed test alone, more tools, more people
    x = {**base, **{d: points(rng, d) for d in EXTRA}}
    R["added"] = {"each_point": {d: {p: round(float(x[d][p].mean()), 4) for p in POINTS} for d in EXTRA},
                  "whole_rule": {d: {"fresh": overall(x[d], 0), "worn": overall(x[d], 1)} for d in EXTRA},
                  "fresh_without": {w: {d: round(overall(x[d], 0, w), 4) for d in x} for w in ("", *POINTS, "jk", "hm", "ag", "dil")},
                  "worn_without": {w: {d: round(overall(x[d], 1, w), 4) for d in x} for w in ("", "j", "k", "jk", "l", "hm")}}
    R["added"]["sealed_only"] = {}
    for n in (50, 100, 150, 200, 300):
        y = {d: points(rng, d, people=n, both=True, trials=4000) for d in ("bad: accuses people", "bad: accuses phone photos", "bad: flags blurred pages", "bad: blind to new tools", "bad: weak on new tools", "good", "very good")}
        R["added"]["sealed_only"][str(n)] = {d: {"j": round(float(v["j"].mean()), 3), "j and k": round(float((v["j"] & v["k"]).mean()), 3), "l": round(float(v["l"].mean()), 3)} for d, v in y.items()}
    R["added"]["share_of_tools_at_40"] = {}
    for n in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16):              # smallest number of tools at 40% that keeps the 25% detector under 1 in 20
        c = {p: (rng.binomial(80, tools(rng, p, 1.35, 100000, n)) >= 32).sum(1) for p in (.11, .25, .60, .75)}
        need = next((i for i in range(1, n + 1) if (c[.25] >= i).mean() < .05), None)
        R["added"]["share_of_tools_at_40"][str(n)] = {"tools needed": need, **({str(p): round(float((v >= need).mean()), 3) for p, v in c.items()} if need else {})}
    OUT.write_text(json.dumps(R, indent=1) + "\n")
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    if "--quick" in sys.argv: OUT = Path("/dev/null")
    main()
