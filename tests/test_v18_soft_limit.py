"""The limit that knows softness, on made-up scores with a known truth."""
import sys

import numpy as np
import pytest

pytest.importorskip("cv2")
sys.path.insert(0, "scripts")
import v18_soft_limit as S  # noqa: E402


def world(r, n, tail=None):
    s = r.uniform(.05, .4, n); z = r.normal(size=n) if tail is None else r.standard_t(tail, n); return s, -2 + 6 * (.4 - s) + (1 + (.4 - s)) * z


def test_every_softness_gets_about_its_goal():
    r = np.random.default_rng(0); f = S.learn(*world(r, 3000), goal=.05); s, q = world(r, 40000); d = S.decide(f, s, q)
    for a, b in ((.05, .12), (.12, .2), (.2, .3), (.3, .4)): assert .035 < np.nanmean(d[(s >= a) & (s < b)]) < .065


def test_never_lower_for_a_softer_page_even_when_the_scores_fall():
    r = np.random.default_rng(1); s = r.uniform(.05, .4, 500); f = S.learn(s, 5 * s + r.normal(size=500)); assert (np.diff(f["limit"]) >= 0).all() and (np.diff(f["sharpness"]) < 0).all()


def test_no_verdict_where_nobody_has_been():
    r = np.random.default_rng(2); s, q = world(r, 200); who = np.arange(200); s[:10] = .01; f = S.learn(s, q, person=who); assert f["no verdict under"] == np.sort(s)[29] and np.isnan(S.decide(f, [.005, .3, np.nan], [0, np.nan, 1.])).all() and S.decide(f, [.3, .3], [99, -99]).tolist() == [1, 0]
    with pytest.raises(ValueError, match="30 are needed"): S.learn(s, q, person=who % 20)          # many pages of few people are few people


def test_the_table_says_the_same():
    f = S.learn(*world(np.random.default_rng(3), 400)); t = S.table(f); assert len(t) == 8 and t[0]["sharpness"] > t[-1]["sharpness"] and t[0]["limit"] <= t[-1]["limit"]
