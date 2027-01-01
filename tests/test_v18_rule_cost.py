"""The made-up good detector really is as good as it is said to be."""
import sys

import numpy as np
import pytest

pytest.importorskip("scipy")
sys.path.insert(0, "scripts")
import v18_rule_cost as C  # noqa: E402


def test_the_limit_gives_the_stated_rate_of_people():
    s = C.scores(np.random.default_rng(0), 400, 500, (0, 0, 0, 0), .9); assert abs((s[..., 0].max(2) > C.limit(.02)).mean() - .02) < .002 and abs(np.corrcoef(s[..., 0, 0].ravel(), s[..., 1, 0].ravel())[0, 1] - .8) < .01


def test_nobody_flagged_is_what_the_formula_says():
    p = C.passes(100, .001, (0, 0, 0, 0), .9, (1., 1., 1.), (1., 1., 1., 1.), tests=4000); assert abs(p["j"] - .999 ** 100) < .015 and p["p"] == 1 and p["j and k"] <= min(p["j"], p["k"])
