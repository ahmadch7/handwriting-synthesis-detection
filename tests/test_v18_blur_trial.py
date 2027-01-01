"""The second reading of the blur trial on invented numbers: every rule can fail on its own."""
import sys

import pytest

sys.path.insert(0, "scripts")
import v18_blur_trial as T  # noqa: E402


def n(h1=.03, h2=.05, copy=.5, pasted=.6, loss=.05):
    """Numbers of one reader: human pages flagged at 1 and 2 px, pages caught sharp, and what blur costs."""
    out = {("human", l, b): .05 if b == 0 else h2 if b == 2 else h1 for l in (*T.LOOKS, "all") for b in T.BLURS}; return out | {(k, "all", b): v - (0 if b == 0 else loss) for k, v in (("copy", copy), ("pasted", pasted)) for b in T.BLURS}


def world(**k):
    good = [n()] * 4; M = {a: good for a in ("control", "real", "both", "match")} | {"today": [n(h1=.3, h2=.4)] * 4} | {f"{a} without pasted": good for a in ("real", "both", "match")} | {"today without pasted": [n(h1=.3)] * 4}; return M | k


def test_everything_right_takes_the_first_arm():
    r = T.second_reading(world(), 200, True); assert r["chosen"] == "real" and all(a["passes"] for a in r["arms"].values())


@pytest.mark.parametrize("bad, rule", [(dict(h1=.09), "cured at 1 px"), (dict(h2=.2), "cured at 2 px"), (dict(copy=.4, pasted=.5), "price"), (dict(loss=.15), "door")])
def test_each_rule_can_fail_alone(bad, rule):
    r = T.second_reading(world(real=[n(**bad)] * 4), 200, True); a = r["arms"]["real"]; assert a[rule] is False and not a["passes"] and r["chosen"] == "both" and (rule == "door" or a["door"])


def test_two_bad_seeds_of_four_fail_although_the_mean_is_fine():
    assert T.second_reading(world(real=[n(h1=0.), n(h1=0.), n(h1=.1), n(h1=.1)]), 200, True)["arms"]["real"]["cured at 1 px"] is False and T.second_reading(world(real=[n(h1=0.)] * 3 + [n(h1=.1)]), 200, True)["arms"]["real"]["cured at 1 px"]


def test_what_cannot_be_decided_is_said():
    assert T.second_reading(world(real=[n(h2=.9)] * 4), 29, True)["arms"]["real"]["cured at 2 px"] is None and T.second_reading(world(real=[n(h2=.9)] * 4), 30, True)["arms"]["real"]["cured at 2 px"] is False
    weak = {a: [n(copy=.1, pasted=.1)] * 4 for a in world()}; r = T.second_reading(weak, 200, True); assert r["chosen"] == "none" and r["arms"]["real"]["price"] is None and r["arms"]["real"]["cured at 1 px"]
    one = {a: [{**x, **{(("copy", "all", b)): .1 for b in T.BLURS}} for x in v] for a, v in world().items()}; one["real"] = [{**x, ("copy", "all", 1.): -.5} for x in one["real"]]; r = T.second_reading(one, 200, True); assert r["kinds that can decide (control catches at least 30% of the sharp pages)"] == ["pasted"] and r["chosen"] == "real"


def test_an_unseen_kind_and_an_unmatched_match():
    r = T.second_reading(world(**{"real without pasted": [{**n(), ("pasted", "all", 1.): .2}] * 4}), 200, True); assert r["arms"]["real"]["holds for pasted letters it never saw"] is False and r["chosen"] == "both"
    bad = [n(h1=.2)] * 4; r = T.second_reading(world(real=bad, both=bad), 200, False); assert r["arms"]["match"]["really matched"] is False and r["chosen"] == "none"
