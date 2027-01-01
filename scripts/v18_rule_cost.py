"""Task X: how often does a GOOD detector pass points j, k and p of the sealed test?   Assumptions: docs/v18_rule_cost_plan.md      -> results/v18_rule_cost.json"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

CASES = {"friendly": dict(move=(0, 0, 0, 0), alike=.95, answer=(.97, .95, .95), left=(1., .98, .95, .6)), "cautious": dict(move=(.1, .2, .3, .4), alike=.8, answer=(.97, .81, .81), left=(.95, .9, .85, .4)), "cautious, first count, built on a wrong number for scans": dict(move=(.1, .2, .3, .4), alike=.8, answer=(.86, .81, .81), left=(.95, .9, .85, .4))}


def scores(r, tests, people, move, alike):
    """tests x people x 3 pictures x 5 steps (sharp, then four blurs). A person part of 0.8, a picture part of 0.2 that drifts from step to step."""
    person, e = r.normal(size=(tests, people, 1, 1)), r.normal(size=(tests, people, 3, 5)); z = e.copy()
    for s in range(1, 5): z[..., s] = alike * z[..., s - 1] + np.sqrt(1 - alike ** 2) * e[..., s]
    return np.sqrt(.8) * person + np.sqrt(.2) * z + np.array([0, *move])


def limit(rate):
    """The score that one of a person's three sharp pictures passes in this share of people."""
    x = np.linspace(-9, 9, 4001); w = norm.pdf(x); w /= w.sum(); f = lambda t: float((w * (1 - norm.cdf((t - np.sqrt(.8) * x) / np.sqrt(.2)) ** 3)).sum()); lo, hi = 0., 9.
    for _ in range(50): m = (lo + hi) / 2; lo, hi = (m, hi) if f(m) > rate else (lo, m)
    return hi


def passes(people, rate, move, alike, answer, left, tests=20000, seed=23):
    r, t, got = np.random.default_rng(seed), limit(rate), []
    for _ in range(tests // 1000):
        S = scores(r, 1000, people, move, alike); u = norm.cdf(np.sqrt(.5) * r.normal(size=(1000, people, 1)) + np.sqrt(.5) * r.normal(size=(1000, people, 3))); q = np.array(answer); A = u[..., None] < q[None, None, :, None] * np.array([1., *left]); hit = (S > t) & A
        j, k = ~hit[..., 0].any((1, 2)), ~hit[..., 1:].any((1, 2, 3)); scan, photo = A[:, :, 0, 0].mean(1) >= .9 - 1e-9, A[:, :, 1:, 0].any(2).mean(1) >= .9 - 1e-9; got.append(np.stack([j, k, j & k, scan, photo, scan & photo, j & k & scan & photo], 1))
    return dict(zip(("j", "k", "j and k", "p, scan", "p, photos", "p", "j, k and p"), np.concatenate(got).mean(0).round(3).tolist()))


def main():
    res = {f"{name}, {n} people, 1 in {round(1 / rate):,} flagged": passes(n, rate, **c) for name, c in CASES.items() for n in (100, 150) for rate in (.001, .0001)}; Path("results/v18_rule_cost.json").write_text(json.dumps(res, indent=1) + "\n"); [print(k, v) for k, v in res.items()]; return res


if __name__ == "__main__":
    main()
