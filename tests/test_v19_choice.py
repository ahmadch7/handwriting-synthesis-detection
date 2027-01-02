"""The choice between V19 versions: wrong lists stop it, a broken ruler stops it, gates come before the number."""
import copy
import sys

import numpy as np
import pytest

sys.path.insert(0, "scripts")
import v19_choice as C  # noqa: E402


def reader(old, new, real=0, limit=.5):
    """A reader that catches these shares; real: so many real pages flagged."""
    row = lambda n, s: [.9 if i < round(s * n) else None if i % 2 else .1 for i in range(n)]
    O = [[k, p, c, v] for k in "abcde" for c in ("clean", "photo") for p, v in enumerate(row(20, old))]; N = [[t, p // 2, v] for t in "uvwxyz" for p, v in enumerate(row(50, new))]
    return {"limit": limit, "old": O, "new": N, "real": [[i // 2, .9 if i < real else .1] for i in range(534)]}


def scores(**v): return {"V9": reader(.85, .02), "V18": reader(.65, .64), "versions": v}


def test_the_rule():
    d = lambda **v: C.decide(scores(**v))["decision"]
    assert d(a=reader(.90, .60), b=reader(.95, .70)) == "b" and d(a=reader(.90, .60), b=reader(.90, .66)) == "a"          # 3 points are no difference: the plainer one
    assert d(a=reader(.85, .90)) == d(a=reader(.95, .50)) == d(a=reader(.95, .90, real=1)) == "NONE goes to the test"
    assert d(a=reader(.80, .98), b=reader(.90, .56)) == "b"          # the gate comes first, however good the number
    S = scores(a=reader(.95, .9, real=1)); S["V9"] = reader(.85, .02, real=1); assert C.decide(S)["decision"] == "a"          # as many as V9 on the same pages
    for R in (S["V9"], S["V18"], S["versions"]["a"]): R["old"] = [x for x in R["old"] if x[2] == "clean"]
    assert C.decide(S)["decision"] == "a"          # old pages in one capture only
    r = C.decide(scores(a=reader(.9, .6))); assert r["numbers"]["V9"] == {"old": .85, "new": .02, "real pages flagged": 0} and r["value"]["a"] == pytest.approx(.75)


def test_every_kind_weighs_the_same_and_silence_is_a_miss():
    R = [["a", 0, .9]] * 90 + [["b", 0, .1]] * 10; assert C.share(R, .5, lambda r: r[0]) == .5 and C.share([["a", 0, None], ["a", 0, .5]], .5, lambda r: r[0]) == .5


def test_a_ruler_that_does_not_show_what_the_test_showed():
    S = scores(a=reader(.95, .9)); S["V18"] = reader(.80, .64); assert C.decide(S)["decision"].startswith("NO DECISION")


def test_wrong_lists_stop_it():
    def bad(f): S = copy.deepcopy(scores(a=reader(.9, .6))); f(S); return S
    for f in (lambda S: S["versions"]["a"]["old"].reverse(), lambda S: S["versions"]["a"]["real"].pop(), lambda S: S["versions"]["a"]["new"][0].__setitem__(-1, float("nan")), lambda S: S["versions"].update({str(i): S["V9"] for i in range(4)}),
              lambda S: S["versions"].clear(), lambda S: [R["old"].pop() for R in (S["V9"], S["V18"], *S["versions"].values())], lambda S: [R.update(new=[x for x in R["new"] if x[0] != "u"]) for R in (S["V9"], S["V18"], *S["versions"].values())], lambda S: [R.update(real=R["real"][:400]) for R in (S["V9"], S["V18"], *S["versions"].values())]):
        with pytest.raises(AssertionError): C.decide(bad(f))


def test_what_the_simulation_says():
    q = C.simulate(4000, margins=(0., .05), many=(1, 4, 12)); v = lambda m, k, n: q[f"margin {m} points, {k} versions"][n]
    assert v(0, 1, "one is chosen") < v(0, 4, "one is chosen") < v(0, 12, "one is chosen") and v(5, 4, "it is truly above V9 on old pages") > v(0, 4, "it is truly above V9 on old pages") and v(5, 4, "one is chosen") < v(0, 4, "one is chosen")
